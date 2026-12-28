import os

from ragagent.agent import RagAgent
from ragagent.knowledge import KnowledgeBase


def main() -> None:
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY in .env first. See README.md.")
    print("Indexing documents...")
    kb = KnowledgeBase.build()
    print(kb.list_documents())
    for item in kb.skipped:
        print(f"Skipped: {item}")
    agent = RagAgent(kb)
    print("Ask a question (Ctrl-D to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not question:
            continue
        try:
            for kind, value in agent.ask(question):
                if kind == "tool":
                    print(f"\n  [{value[0]} {value[1]}]", flush=True)
                elif kind == "references":
                    for ref in value:
                        print(f"\n  [{ref.number}] {ref.title} > {ref.section}: {ref.link or ref.source}", end="")
                else:
                    print(value, end="", flush=True)
            print()
        except Exception as error:  # show it and keep the chat open
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
