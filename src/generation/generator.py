import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class GeminiGenerator:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=45_000,
                retry_options=types.HttpRetryOptions(
                    attempts=2,
                    initial_delay=1.0,
                    max_delay=2.0,
                    http_status_codes=[408, 429, 500, 502, 503, 504]
                )
            )
        )
    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict]
    ) -> str:

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            return (
                "I couldn't find relevant information "
                "in the uploaded document."
            )

        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk["metadata"]["source"]
            page = chunk["metadata"]["page"]

            context_parts.append(
                f"[Source: {source}, Page: {page}]\n"
                f"{chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are CourseMate, an academic learning assistant.

Your responsibility is to help students understand their uploaded
course material accurately and clearly.

IMPORTANT SOURCE RULES:
1. Use the supplied document as the primary source.
2. Never pretend that information absent from the document is present.
3. Assess whether the student's question is directly covered,
   partially covered, or not covered by the retrieved context.

4. If DIRECTLY COVERED:
   Answer using the retrieved document passages and cite page numbers.

5. If PARTIALLY COVERED:
   Explain what the document actually covers.
   Clearly identify which parts of the question are not addressed.
   Do not fill missing information with unsupported claims.

6. If NOT COVERED:
   Clearly state that the uploaded document does not contain
   sufficient information to answer the question.
   You may briefly mention related concepts found in the document,
   but do not present them as an answer to the missing topic.

7. Cite page numbers for document-supported claims.
8. Never invent citations.
9. Never imply that related concepts are equivalent to the
   topic being asked about.

ANSWER STRUCTURE:

Use the following sections when relevant.

## Direct Answer
Give a concise answer or clearly state whether
the document covers the requested topic.

## Explanation
Explain the concept using the available document context.
Omit this section if there is nothing useful to explain.

## Comparison
Use a Markdown table only when comparison is relevant.
Otherwise omit this section.

## Important Points
List the key document-supported facts.

## Key Takeaway
End with a short revision summary.

Do not number the headings.
Do not include empty or irrelevant sections.

FORMATTING:
- Use clear headings and concise paragraphs.
- Bold important terminology.
- Avoid unnecessarily complicated sentences.
- Avoid repeating the same information.
- Do not force sections that are irrelevant.
- Do not introduce unsupported technical claims.

DOCUMENT CONTEXT:
{context}

STUDENT QUESTION:
{question}

Generate the answer now.
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=1200,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                )
            )
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text