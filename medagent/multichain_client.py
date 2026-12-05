"""
multichain_client.py - how Python talks to MultiChain.

  multichain-util   creates the chain configuration (once)
  multichaind       is the node; it keeps running in the background
  multichain-cli    sends one command from CMD (used in the live demonstration)
  JSON-RPC          the same commands sent by Python as HTTP requests to 127.0.0.1

multichain-cli is itself only a JSON-RPC client, so CMD and Python see the same data.
The RPC port, user name and password are read from the files MultiChain generated;
nothing is hard-coded.
"""
import re
import subprocess
import time

import requests

import config
from medagent.utils import get_logger

log = get_logger("multichain")
NODE_LOG = config.LOGS / "multichain_node.log"


class ChainError(RuntimeError):
    """Any problem while talking to the node, with a readable message."""


class MultiChainClient:
    def __init__(self):
        self.name = config.CHAIN_NAME
        self.dir = config.CHAIN_DATADIR / self.name

    # ---------------------------------------------------------- settings
    def _setting(self, filename, key):
        path = self.dir / filename
        if not path.exists():
            raise ChainError(f"Chain '{self.name}' does not exist yet. Run: python main.py chain-start")
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([^\s#]+)", path.read_text(encoding="utf-8", errors="replace"), re.M)
        if not m:
            raise ChainError(f"'{key}' not found in {path}")
        return m.group(1)

    @property
    def rpc_port(self):
        """rpcport in multichain.conf wins over the chain default, so a copy of the project can run its own node."""
        try:
            return int(self._setting("multichain.conf", "rpcport"))
        except ChainError:
            return int(self._setting("params.dat", "default-rpc-port"))

    # ---------------------------------------------------------- JSON-RPC
    def rpc(self, method, *params, timeout=20):
        auth = (self._setting("multichain.conf", "rpcuser"), self._setting("multichain.conf", "rpcpassword"))
        try:
            r = requests.post(f"http://127.0.0.1:{self.rpc_port}", auth=auth, timeout=timeout,
                              json={"id": 1, "method": method, "params": list(params), "chain_name": self.name})
            body = r.json()
        except requests.ConnectionError as e:
            raise ChainError("MultiChain node is not running. Run: python main.py chain-start") from e
        except (requests.RequestException, ValueError) as e:
            raise ChainError(f"MultiChain did not answer '{method}' properly: {e}") from e
        if body.get("error"):
            raise ChainError(f"{method}: {body['error'].get('message')}")
        return body["result"]

    # ---------------------------------------------------------- node
    def status(self):
        """(ready?, message) - never raises, so it is safe to call from the UI."""
        try:
            i = self.rpc("getinfo", timeout=5)
            return True, f"Node ready - chain {i['chainname']}, block {i['blocks']}, RPC port {self.rpc_port}"
        except ChainError as e:
            return False, str(e)

    def start(self, wait=90):
        """Create the chain when needed, start the node and wait until it answers."""
        ok, msg = self.status()
        if ok:
            return f"{msg} (was already running)"
        for exe in ("multichaind", "multichain-util"):
            if not config.multichain_exe(exe):
                raise ChainError(f"{exe}.exe not found. Set MULTICHAIN_DIR in .env")
        config.CHAIN_DATADIR.mkdir(parents=True, exist_ok=True)
        datadir = f"-datadir={config.CHAIN_DATADIR}"
        if not (self.dir / "params.dat").exists():
            r = subprocess.run([config.multichain_exe("multichain-util"), "create", self.name, datadir],
                               capture_output=True, text=True)
            if r.returncode or not (self.dir / "params.dat").exists():
                raise ChainError(f"Chain creation failed: {r.stdout}{r.stderr}")
        # The node listens on this computer only. Detached: it survives the Python process.
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        # Programs such as an editor may close everything they started. "Breakaway" takes the node out of that group.
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
        command = [config.multichain_exe("multichaind"), self.name, datadir, "-bind=127.0.0.1"]
        with open(NODE_LOG, "a", encoding="utf-8") as out:
            try:
                proc = subprocess.Popen(command, stdout=out, stderr=out, stdin=subprocess.DEVNULL, creationflags=flags | breakaway)
            except PermissionError:                      # Windows does not allow it here: start normally
                log.warning("The node could not be separated from the program that started it.")
                proc = subprocess.Popen(command, stdout=out, stderr=out, stdin=subprocess.DEVNULL, creationflags=flags)
        end = time.time() + wait
        while time.time() < end:
            ok, msg = self.status()
            if ok:
                log.info(msg)
                return msg
            if proc.poll() is not None:
                break
            time.sleep(1)
        tail = NODE_LOG.read_text(encoding="utf-8", errors="replace")[-800:]
        raise ChainError(f"Node did not become ready. Last node output:\n{tail}")

    def stop(self):
        return self.rpc("stop")

    # ---------------------------------------------------------- streams
    def ensure_stream(self, stream):
        """Create the stream when missing, then subscribe so its items can be read."""
        created = None
        if stream not in {s["name"] for s in self.rpc("liststreams")}:
            # open=false: only addresses with write permission can publish
            created = self.rpc("create", "stream", stream, False)
        self.rpc("subscribe", stream)
        return created

    def publish_json(self, stream, key, obj):
        """Store a JSON object under a key and return the transaction id."""
        return self.rpc("publish", stream, key, {"json": obj})

    def items(self, stream, key, count=10):
        """Newest `count` items of a key, oldest first, with their JSON content."""
        out = []
        for it in self.rpc("liststreamkeyitems", stream, key, False, count, -count):
            data = it["data"]
            if isinstance(data, dict) and "json" not in data and "txid" in data:
                # Large items are returned as a reference and fetched separately.
                data = self.rpc("gettxoutdata", data["txid"], data["vout"])
            out.append({"txid": it["txid"], "confirmations": it.get("confirmations", 0), "time": it.get("time"),
                        "publishers": it["publishers"], "json": data.get("json") if isinstance(data, dict) else None})
        return out
