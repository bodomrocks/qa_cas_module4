"""
run_cli.py

Small interactive command line interface for the BV QA system.

It imports BVQASystem from qa_system.py, loads models and indexes once,
then repeatedly asks for a question and prints the answer + citation.
"""

from qa_system import BVQASystem


def main():
    # Load system once (models + indexes). This is the slow part.
    qa = BVQASystem(use_gpu=True)

    print("BV QA CLI (empty input to quit)")
    print("-" * 60)

    while True:
        question = input("Frage> ").strip()
        if not question:
            break

        # Predict; debug=False means no internal rerank listing printed
        pred = qa.predict(question, debug=False)

        if pred["abstained"]:
            print("\nAntwort: [KEINE EIND. STELLE GEFUNDEN – ABSTAIN]")
        else:
            print("\nAntwort:", pred["answer"])

        print(f"Quelle: {pred['article_num']} ({pred['heading']}) [{pred['article_id']}]")
        print(f"Text: {pred['full_article_text']}")
        print(f"Scores: rerank={pred['rerank_score']:.4f} | reader={pred['reader_score']:.4f}")
        print("-" * 60)



if __name__ == "__main__":
    main()
