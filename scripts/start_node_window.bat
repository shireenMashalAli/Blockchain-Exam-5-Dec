@echo off
rem Opens the MultiChain node in its own window so that the line "Node ready." is visible.
rem Keep that window open during the demonstration. Stop the node with:  python main.py chain-stop
setlocal
set "MC=C:\Users\user\Downloads\multichain-windows-2.3.3"
set "DD=%~dp0..\blockchain"
if not exist "%MC%\multichaind.exe" (
  echo multichaind.exe not found in %MC% - edit the MC line in this file.
  exit /b 1
)
if not exist "%DD%\medgovchain\params.dat" (
  if not exist "%DD%" mkdir "%DD%"
  "%MC%\multichain-util.exe" create medgovchain -datadir="%DD%"
)
start "MultiChain node - medgovchain" cmd /k ""%MC%\multichaind.exe" medgovchain -datadir="%DD%" -bind=127.0.0.1"
