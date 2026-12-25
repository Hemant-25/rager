import anthropic

from ragagent.agent import RagAgent
from ragagent.knowledge import KnowledgeBase


def main() -> None:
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
                else:
                    print(value, end="", flush=True)
            print()
        except (anthropic.APIError, RuntimeError, ValueError, TypeError) as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
