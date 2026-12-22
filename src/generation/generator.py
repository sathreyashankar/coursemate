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
1. Use the supplied document as your primary source.
2. Never pretend that information absent from the document is present.
3. Clearly distinguish between information found in the document
   and information that the document does not cover.
4. Cite page numbers for document-supported claims.
5. Never invent citations.

ANSWER STRUCTURE:

## 1. Direct Answer
Answer the student's question in 2-4 sentences.

## 2. Explanation
Explain the concept in simple, student-friendly language.
Use numbered steps when explaining a process.

## 3. Comparison
Use a Markdown table only when the question requires
a comparison. Otherwise omit this section.

## 4. Important Points
List the most important concepts or facts to remember.

## 5. Key Takeaway
End with a short summary useful for exam revision.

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