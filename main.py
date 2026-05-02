"""
Interactive CLI for the SQL Agent.

Run: python main.py
or:  python main.py --seed   (seed DB first, then start)

Type your question, press Enter. Type 'quit' to exit.
"""

import sys
import os
import argparse

# Make sure we run from the right directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description="Agentic SQL Query Generator")
    parser.add_argument("--seed", action="store_true", help="Seed the database before starting")
    parser.add_argument("--no-verbose", action="store_true", help="Hide step-by-step trace")
    args = parser.parse_args()

    if args.seed:
        print("Seeding database...")
        import seed_db  # runs the seed script
        print()

    # Import agent after seeding (so DB exists)
    from agent import run_agent

    print("=" * 60)
    print("  Agentic SQL Query Generator")
    print("  Model: gemma4:e2b via Ollama")
    print("  Database: shop.db (customers, products, orders)")
    print("=" * 60)
    print("\nExample questions to try:")
    print("  • What tables are in the database?")
    print("  • Who are the top 3 customers by total spend?")
    print("  • What is the best-selling product category?")
    print("  • Show me all pending orders with customer names")
    print("  • How many orders were placed each month in 2025?")
    print("\nType 'quit' to exit.\n")

    verbose = not args.no_verbose

    while True:
        try:
            question = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        try:
            answer = run_agent(question, verbose=verbose)
            print(f"\nFinal answer:\n{answer}\n")
        except Exception as e:
            print(f"\nError: {e}")
            print("Is Ollama running? Try: ollama serve\n")


if __name__ == "__main__":
    main()
