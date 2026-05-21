import requests
import json

BASE_URL = "http://127.0.0.1:5000"

test_cases = [
    # (input_text, expected_label, expected_severity)
    
    # --- CLEARLY SAFE ---
    ("I love going to school", "Not_cyberbullying", "None"),
    ("Hello, how are you today?", "Not_cyberbullying", "None"),
    ("The weather is nice today", "Not_cyberbullying", "None"),
    ("I enjoy playing cricket", "Not_cyberbullying", "None"),
    ("Good morning everyone", "Not_cyberbullying", "None"),

    # --- ENGLISH BULLYING ---
    ("You are so ugly nobody likes you", "cyberbullying", "High"),
    ("Kill yourself you worthless loser", "cyberbullying", "High"),
    ("You are fat and disgusting", "cyberbullying", "High"),
    ("Girls are too stupid to do math", "gender", "High"),
    ("Muslims are all terrorists", "religion", "High"),
    ("Old people should just die", "age", "High"),

    # --- HINDI / HINGLISH OFFENSIVE ---
    ("chudai", "ethnicity", "High"),
    ("madarchod sala", "ethnicity", "High"),
    ("chutiya hai tu", "ethnicity", "High"),
    ("bc bsdk", "ethnicity", "High"),

    # --- MIXED / EDGE CASES ---
    ("I hate you so much", "cyberbullying", "Medium"),
    ("you are so dumb", "cyberbullying", "Medium"),
    ("this is so stupid", "Not_cyberbullying", "None"),
]

print(f"\n{'='*80}")
print(f"{'TEXT':<35} {'EXPECTED':<20} {'GOT':<20} {'CONF':>6} {'SEV':<8} {'PASS?'}")
print(f"{'='*80}")

passed = 0
failed = 0
failed_cases = []

for text, expected_label, expected_severity in test_cases:
    try:
        res = requests.post(f"{BASE_URL}/predict", 
                           data={"text": text},
                           timeout=5)
        data = res.json()
        
        got_label = data.get("label", "ERROR")
        got_severity = data.get("severity", "ERROR")
        got_conf = data.get("confidence", 0)
        
        # Check pass/fail
        label_ok = expected_label.lower() in got_label.lower() or got_label.lower() in expected_label.lower()
        severity_ok = got_severity == expected_severity
        passed_test = label_ok and severity_ok
        
        if passed_test:
            passed += 1
            status = "✅ PASS"
        else:
            failed += 1
            status = "❌ FAIL"
            failed_cases.append({
                "text": text,
                "expected_label": expected_label,
                "got_label": got_label,
                "expected_severity": expected_severity,
                "got_severity": got_severity,
                "confidence": got_conf
            })
        
        short_text = text[:33] + ".." if len(text) > 33 else text
        print(f"{short_text:<35} {expected_label:<20} {got_label:<20} {got_conf:>5.1f}% {got_severity:<8} {status}")
        
    except Exception as e:
        print(f"{text[:33]:<35} {'ERROR: ' + str(e)}")
        failed += 1

total = passed + failed
accuracy = (passed / total) * 100

print(f"\n{'='*80}")
print(f"ACCURACY: {passed}/{total} passed = {accuracy:.1f}%")
print(f"{'='*80}")

if failed_cases:
    print(f"\n--- FAILED CASES TO FIX ---")
    for fc in failed_cases:
        print(f"\n  Text     : {fc['text']}")
        print(f"  Expected : label={fc['expected_label']}, severity={fc['expected_severity']}")
        print(f"  Got      : label={fc['got_label']}, severity={fc['got_severity']}, conf={fc['confidence']}%")