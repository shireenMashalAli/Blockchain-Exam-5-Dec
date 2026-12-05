"""
lexicon.py - controlled vocabulary that links everyday words to ICD codes.

Each concept is:  id: (display name, [synonyms], [ICD-9 prefixes], [ICD-10 prefixes])
ICD codes are written without dots because that is how MIMIC-IV stores them.
MIMIC-IV mixes both ICD versions, so each concept lists both and the two coding
systems collapse into ONE feature.

The vocabulary was written for this project. Code titles are checked against the
NLM Clinical Tables service and stored in data/reference/icd_titles.csv.
"""

SYMPTOMS = {
    "nausea": ("Nausea", ["nausea", "nauseous", "nauseated", "feeling sick to my stomach", "queasy", "queasiness"], ["78701", "78702"], ["R110", "R112"]),
    "vomiting": ("Vomiting", ["vomiting", "vomit", "vomited", "throwing up", "threw up", "emesis", "puking"], ["78701", "78703"], ["R111", "R112"]),
    "fever": ("Fever", ["fever", "feverish", "pyrexia", "febrile", "high temperature", "raised temperature", "running a temperature"], ["78060", "78061", "78062", "78063"], ["R50"]),
    "cough": ("Cough", ["cough", "coughing", "coughs", "dry cough", "productive cough", "coughing up phlegm"], ["7862"], ["R05"]),
    "chest_pain": ("Chest pain", ["chest pain", "pain in my chest", "chest tightness", "chest pressure", "chest discomfort", "tightness in my chest"], ["7865"], ["R071", "R072", "R078", "R079"]),
    "dyspnea": ("Shortness of breath", ["shortness of breath", "short of breath", "breathlessness", "breathless", "difficulty breathing", "trouble breathing", "dyspnea", "cannot breathe", "can't breathe"], ["78605", "78609", "78602"], ["R060"]),
    "wheezing": ("Wheezing", ["wheezing", "wheeze", "whistling breath"], ["78607"], ["R062"]),
    "headache": ("Headache", ["headache", "headaches", "head pain", "pain in my head", "my head hurts", "head ache"], ["7840"], ["R51"]),
    "dizziness": ("Dizziness", ["dizziness", "dizzy", "lightheaded", "light headed", "lightheadedness", "vertigo"], ["7804"], ["R42"]),
    "syncope": ("Fainting", ["fainting", "fainted", "syncope", "passed out", "blacked out", "lost consciousness"], ["7802"], ["R55"]),
    "fatigue": ("Fatigue", ["fatigue", "fatigued", "tired", "tiredness", "exhausted", "exhaustion", "malaise", "lethargy", "no energy"], ["7807"], ["R53"]),
    "abdominal_pain": ("Abdominal pain", ["abdominal pain", "stomach pain", "stomach ache", "stomachache", "belly pain", "tummy ache", "pain in my abdomen", "stomach cramps"], ["7890"], ["R10"]),
    "diarrhea": ("Diarrhoea", ["diarrhea", "diarrhoea", "loose stools", "loose motions", "watery stools"], ["78791"], ["R197"]),
    "constipation": ("Constipation", ["constipation", "constipated", "hard stools", "unable to pass stool"], ["5640"], ["K590"]),
    "heartburn": ("Heartburn", ["heartburn", "acid reflux", "acidity", "burning in my chest after eating", "indigestion"], ["7871"], ["R12"]),
    "dysphagia": ("Difficulty swallowing", ["dysphagia", "difficulty swallowing", "trouble swallowing", "hard to swallow"], ["7872"], ["R131"]),
    "appetite_loss": ("Loss of appetite", ["loss of appetite", "no appetite", "poor appetite", "anorexia", "not hungry"], ["7830"], ["R630"]),
    "weight_loss": ("Weight loss", ["weight loss", "losing weight", "lost weight"], ["78321"], ["R634"]),
    "palpitations": ("Palpitations", ["palpitations", "heart racing", "racing heart", "pounding heart", "heart fluttering"], ["7851"], ["R002"]),
    "tachycardia": ("Rapid heartbeat", ["tachycardia", "rapid heartbeat", "fast heart rate", "fast pulse"], ["7850"], ["R000"]),
    "edema": ("Swelling (oedema)", ["swelling", "swollen legs", "swollen ankles", "edema", "oedema", "leg swelling"], ["7823"], ["R60"]),
    "confusion": ("Confusion / altered mental state", ["confusion", "confused", "disoriented", "disorientation", "altered mental status"], ["78097", "2982"], ["R410", "R4182"]),
    "seizure": ("Seizure", ["seizure", "seizures", "convulsion", "convulsions", "having a fit"], ["7803"], ["R56"]),
    "insomnia": ("Insomnia", ["insomnia", "cannot sleep", "can't sleep", "trouble sleeping", "sleeplessness"], ["78052"], ["G470"]),
    "sore_throat": ("Sore throat", ["sore throat", "throat pain", "painful throat", "scratchy throat"], ["7841", "462"], ["R070", "J029"]),
    "runny_nose": ("Runny or blocked nose", ["runny nose", "blocked nose", "stuffy nose", "nasal congestion", "rhinorrhea", "sneezing"], ["47819"], ["R0981", "J3489"]),
    "epistaxis": ("Nosebleed", ["nosebleed", "nose bleed", "epistaxis", "bleeding nose"], ["7847"], ["R040"]),
    "hemoptysis": ("Coughing blood", ["coughing blood", "coughing up blood", "hemoptysis", "haemoptysis", "blood in my sputum"], ["7863"], ["R042"]),
    "hematemesis": ("Vomiting blood", ["vomiting blood", "hematemesis", "haematemesis", "throwing up blood", "blood in my vomit"], ["5780"], ["K920"]),
    "melena": ("Blood in stool / black stool", ["blood in my stool", "bloody stool", "bloody stools", "black stool", "black stools", "rectal bleeding", "melena"], ["5781", "5693"], ["K921", "K625"]),
    "hematuria": ("Blood in urine", ["blood in my urine", "bloody urine", "hematuria", "haematuria"], ["5997"], ["R31"]),
    "dysuria": ("Painful urination", ["dysuria", "painful urination", "burning urination", "burning when i pee", "pain when urinating"], ["7881"], ["R300"]),
    "urinary_retention": ("Urinary retention", ["urinary retention", "cannot urinate", "unable to urinate", "can't pee"], ["7882"], ["R33"]),
    "urinary_incontinence": ("Urinary incontinence", ["urinary incontinence", "incontinence", "leaking urine"], ["7883"], ["R32", "N394"]),
    "urinary_frequency": ("Frequent urination", ["frequent urination", "urinating often", "peeing a lot", "polyuria"], ["78841", "78842"], ["R350", "R358"]),
    "rash": ("Skin rash", ["rash", "skin rash", "red spots", "skin eruption"], ["7821"], ["R21"]),
    "itching": ("Itching", ["itching", "itchy", "itchy skin", "pruritus", "hives"], ["698", "708"], ["L29", "L50"]),
    "jaundice": ("Jaundice", ["jaundice", "yellow skin", "yellow eyes", "yellowing of my skin"], ["7824"], ["R17"]),
    "back_pain": ("Back pain", ["back pain", "backache", "lower back pain", "pain in my back"], ["7245", "7242"], ["M545", "M549"]),
    "joint_pain": ("Joint pain", ["joint pain", "painful joints", "arthralgia", "aching joints", "knee pain"], ["7194"], ["M255"]),
    "muscle_pain": ("Muscle pain", ["muscle pain", "body aches", "body ache", "muscle aches", "myalgia", "aching muscles"], ["7291"], ["M791"]),
    "weakness": ("General weakness", ["weakness", "general weakness", "feeling weak", "weak muscles"], ["72887"], ["M6281", "R531"]),
    "numbness": ("Numbness or tingling", ["numbness", "numb", "tingling", "pins and needles", "paresthesia"], ["7820"], ["R20"]),
    "speech_difficulty": ("Speech difficulty", ["slurred speech", "difficulty speaking", "trouble speaking", "aphasia"], ["7843", "78451"], ["R470", "R4781"]),
    "blurred_vision": ("Blurred or lost vision", ["blurred vision", "blurry vision", "loss of vision", "vision loss", "double vision"], ["3688", "3682", "3689"], ["H538", "H532", "H547"]),
    "chills": ("Chills", ["chills", "shivering", "shaking chills", "rigors"], ["78064"], ["R6883"]),
    "sweating": ("Excessive sweating", ["sweating", "night sweats", "excessive sweating", "diaphoresis"], ["7808"], ["R61"]),
    "neck_stiffness": ("Stiff neck", ["stiff neck", "neck stiffness"], ["7235"], ["M436", "R291"]),
    "anxiety": ("Anxiety", ["anxiety", "anxious", "panic", "panic attack"], ["3000"], ["F41"]),
    "suicidal_ideation": ("Suicidal thoughts", ["suicidal", "suicidal thoughts", "want to kill myself", "want to die", "end my life"], ["V6284"], ["R45851"]),
}

# Long-standing conditions a user may mention as medical history.
CONDITIONS = {
    "diabetes": ("Diabetes mellitus", ["diabetes", "diabetic", "high blood sugar"], ["250"], ["E10", "E11", "E13"]),
    "hypertension": ("Hypertension", ["hypertension", "high blood pressure", "hypertensive"], ["401", "402", "403", "404"], ["I10", "I11", "I12", "I13"]),
    "ckd": ("Chronic kidney disease", ["chronic kidney disease", "kidney disease", "kidney failure", "ckd", "dialysis"], ["585"], ["N18"]),
    "heart_failure": ("Heart failure", ["heart failure", "congestive heart failure"], ["428"], ["I50"]),
    "ischemic_heart": ("Ischaemic heart disease", ["coronary artery disease", "heart attack", "ischemic heart disease", "angina"], ["410", "411", "412", "413", "414"], ["I20", "I21", "I22", "I24", "I25"]),
    "arrhythmia": ("Atrial fibrillation / arrhythmia", ["atrial fibrillation", "arrhythmia", "irregular heartbeat", "long qt"], ["427"], ["I47", "I48", "I49", "I4581"]),
    "asthma": ("Asthma", ["asthma", "asthmatic"], ["493"], ["J45"]),
    "copd": ("COPD", ["copd", "emphysema", "chronic bronchitis"], ["491", "492", "496"], ["J41", "J42", "J43", "J44"]),
    "liver_disease": ("Chronic liver disease", ["liver disease", "cirrhosis", "hepatitis", "liver failure"], ["571", "0704", "0705"], ["K70", "K72", "K73", "K74", "K76", "B18"]),
    "peptic_ulcer": ("Peptic ulcer / GI bleed history", ["peptic ulcer", "stomach ulcer", "gastric ulcer", "duodenal ulcer"], ["531", "532", "533"], ["K25", "K26", "K27"]),
    "gerd": ("Gastro-oesophageal reflux disease", ["gerd", "reflux disease"], ["53081", "53011"], ["K21"]),
    "stroke": ("Stroke / cerebrovascular disease", ["stroke", "brain hemorrhage", "mini stroke"], ["430", "431", "432", "433", "434", "436", "438"], ["I60", "I61", "I62", "I63", "I69"]),
    "epilepsy": ("Epilepsy", ["epilepsy", "epileptic"], ["345"], ["G40"]),
    "parkinson": ("Parkinson's disease", ["parkinson's disease", "parkinsons", "parkinson disease"], ["332"], ["G20"]),
    "dementia": ("Dementia", ["dementia", "alzheimer's", "alzheimers"], ["290", "2941", "2942", "3310"], ["F01", "F02", "F03", "G30"]),
    "depression": ("Depression", ["depression", "depressed"], ["311", "2962", "2963"], ["F32", "F33"]),
    "hypothyroid": ("Hypothyroidism", ["hypothyroidism", "underactive thyroid"], ["244"], ["E03"]),
    "hyperlipidemia": ("High cholesterol", ["high cholesterol", "hyperlipidemia", "cholesterol"], ["272"], ["E78"]),
    "obesity": ("Obesity", ["obesity", "obese"], ["2780"], ["E66"]),
    "anemia": ("Anaemia", ["anemia", "anaemia", "low hemoglobin"], ["280", "281", "283", "285"], ["D50", "D51", "D53", "D62", "D63", "D64"]),
    "cancer": ("Cancer", ["cancer", "tumor", "tumour", "leukemia", "lymphoma"], ["14", "15", "16", "17", "18", "190", "191", "192", "193", "194", "195", "196", "197", "198", "199", "20"], ["C"]),
    "hiv": ("HIV", ["hiv", "aids"], ["042", "V08"], ["B20", "Z21"]),
    "tobacco": ("Tobacco use", ["smoker", "smoking", "i smoke", "tobacco"], ["3051", "V1582"], ["F17", "Z87891", "Z720"]),
    "alcohol": ("Alcohol use disorder", ["alcoholic", "alcohol abuse", "heavy drinking", "drink heavily"], ["303", "3050"], ["F10"]),
    "anticoagulant": ("Long-term blood thinner use", ["blood thinner", "blood thinners", "warfarin", "anticoagulant"], ["V5861"], ["Z7901"]),
    "osteoporosis": ("Osteoporosis", ["osteoporosis"], ["7330"], ["M80", "M81"]),
    "pregnancy": ("Pregnancy", ["pregnant", "pregnancy", "expecting a baby"], ["V22", "V23", "63", "64", "65", "66", "67"], ["O", "Z33", "Z34", "Z3A"]),
}

# Symptoms that need urgent assessment, with the message shown to the user.
RED_FLAGS = {
    "chest_pain": "Chest pain can be a sign of a heart attack or a lung clot.",
    "dyspnea": "Difficulty breathing needs urgent assessment.",
    "hemoptysis": "Coughing blood needs urgent assessment.",
    "hematemesis": "Vomiting blood needs urgent assessment.",
    "melena": "Blood in the stool or black stool needs urgent assessment.",
    "syncope": "Fainting needs urgent assessment.",
    "seizure": "A seizure needs urgent assessment.",
    "confusion": "New confusion needs urgent assessment.",
    "speech_difficulty": "Sudden speech difficulty can be a sign of a stroke.",
    "blurred_vision": "Sudden loss or change of vision needs urgent assessment.",
    "suicidal_ideation": "If you are thinking about ending your life, contact local emergency services or someone you trust right now. You do not have to face this alone.",
}
RED_FLAG_COMBINATIONS = [
    ({"fever", "neck_stiffness"}, "Fever with a stiff neck can be a sign of meningitis."),
    ({"fever", "jaundice"}, "Fever with jaundice needs urgent assessment."),
]


def matches(code, version, concept):
    """True when an ICD code (no dot) belongs to a concept, respecting the ICD version."""
    prefixes = concept[2] if str(version) == "9" else concept[3]
    return any(code.startswith(p) for p in prefixes)
