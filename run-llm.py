"""Generate a frozen policy with one Chat Completions request for the chosen scenario."""

import argparse
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.llm.policy import build_policy
from src.llm.prompts import prompt_for
from src.llm.runtime import load_dotenv
from src.scenarios import ROOT, SATELLITE_CONFIG, load_config, project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=SATELLITE_CONFIG)
    parser.add_argument("--model", help="override WSP_MODEL for this request")
    parser.add_argument("--out", help="fresh directory for the generated policy")
    parser.add_argument("--prepare-only", action="store_true", help="print the prompt offline")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds")
    args = parser.parse_args()
    try:
        scene = load_config(args.config)
        prompt = prompt_for(scene)
        if args.prepare_only:
            print(prompt)
            return
        env = load_dotenv(ROOT / ".env", os.environ.copy())
        key = env.get("WSP_API_KEY") or env.get("OPENAI_API_KEY")
        model = args.model or env.get("WSP_MODEL")
        if not key or not model:
            parser.error("set WSP_API_KEY and WSP_MODEL in your environment or local .env")
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        base = (env.get("WSP_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        request = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", "Bearer " + key)
        out = project_path(args.out or scene.llm["output"])
        out.mkdir(parents=True, exist_ok=False)
        try:
            with urlopen(request, timeout=args.timeout) as response:
                result = json.load(response)
            choice = result["choices"][0]
            message = choice["message"]
            if (choice.get("finish_reason") != "stop" or message.get("tool_calls")
                    or not isinstance(message.get("content"), str)):
                raise ValueError("the model did not return a complete text response")
            reply = message["content"]
            build_policy(scene, reply)
            record = {"scenario": scene.kind, "environment": scene.environment,
                      "hidden": scene.ppo["hidden"], "model": result.get("model") or model,
                      "reply": reply}
            file = out / "policy.json"
            file.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        finally:
            if not any(out.iterdir()):
                out.rmdir()
        print(f"Saved one model response as a frozen policy at {file}")
    except HTTPError as exc:
        parser.exit(1, f"Provider returned HTTP {exc.code}. No retry was made.\n")
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
