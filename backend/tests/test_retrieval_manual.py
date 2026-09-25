from backend.agents.retrieval import retrieve

for category in ["structuring", "mule-account pass-through"]:
    results = retrieve(category)
    print(f"\n--- {category} ---")
    for r in results:
        print(r['citation'], '|', r['text'][:150], '...')