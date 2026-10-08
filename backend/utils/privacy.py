import hashlib
def _mask_id(account_id: str) -> str:
    hash_value = hashlib.sha256(account_id.encode()).hexdigest()
    short_hash = hash_value[:6]
    return f"ACC_{short_hash}"

def mask_pii(transaction: dict) -> dict:
    masked = transaction.copy()
    if "nameOrig" in masked:
        masked["nameOrig"] = _mask_id(str(masked["nameOrig"]))
    if "nameDest" in masked:
        masked["nameDest"] = _mask_id(str(masked["nameDest"]))
    return masked

if __name__ == "__main__":
    transaction = {
        "step": 1,
        "type": "TRANSFER",
        "amount": 50000,
        "nameOrig": "C956959892",
        "nameDest": "M123456789",
        "isFraud": 1
    }

    masked = mask_pii(transaction)

    print("Original:")
    print(transaction)

    print("\nMasked:")
    print(masked)
    
    print("\nConsistency test:")

    print(_mask_id("C956959892"))
    print(_mask_id("C956959892"))
    print(_mask_id("M123456789"))