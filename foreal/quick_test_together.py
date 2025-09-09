#!/usr/bin/env python3
import json, os, sys
from together_runner import run_prompt, get_api_key

def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "deepseek-ai/DeepSeek-V3"
    path = sys.argv[2] if len(sys.argv) > 2 else "forecasting_prompts_preSep_part1.jsonl"
    # read first prompt
    with open(path, "r", encoding="utf-8") as f:
        line = f.readline()
    rec = json.loads(line)
    prompt = rec.get("prompt") or rec.get("question") or "Say 'yes' and confidence 0.5 as JSON"
    api_key = get_api_key()
    try:
        resp = run_prompt(api_key, model, prompt, timeout=45)
        print("OK", json.dumps(resp))
    except Exception as e:
        import traceback
        print("ERR", str(e))
        # If it's an HTTPError, try to print response details
        try:
            import requests
            if isinstance(e, requests.exceptions.HTTPError) and hasattr(e, 'response') and e.response is not None:
                print('STATUS', e.response.status_code)
                try:
                    print('BODY', e.response.text[:1000])
                except Exception:
                    pass
        except Exception:
            pass
        traceback.print_exc()

if __name__ == "__main__":
    main()
