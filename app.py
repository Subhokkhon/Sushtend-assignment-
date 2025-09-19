import streamlit as st
import csv
import os
import unicodedata
import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from typing import Literal


from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq   


load_dotenv()


model = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)


class Analysis(BaseModel):
    summary: str = Field(..., description="2–3 sentence summary of the transcript")
    sentiment: Literal["Positive", "Neutral", "Negative"] = Field(..., description="Sentiment classification")

parser = PydanticOutputParser(pydantic_object=Analysis)


prompt = PromptTemplate(
    template=(
        "You are an AI assistant analyzing customer support transcripts.\n\n"
        "Transcript:\n{transcript}\n\n"
        "Tasks:\n"
        "1. Summarize the conversation in 2–3 sentences.\n"
        "2. Extract the customer’s sentiment as one word: Positive, Neutral, or Negative.\n\n"
        "{format_instruction}"
    ),
    input_variables=['transcript'],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)


def clean_text(text: str) -> str:
    """Normalize quotes and remove special characters"""
    return unicodedata.normalize("NFKC", text).replace("“", "\"").replace("”", "\"").replace("’", "'")


def analyze_with_groq(transcript: str):
    transcript = clean_text(transcript)
    try:
        chain = prompt | model | parser
        result: Analysis = chain.invoke({"transcript": transcript})
        return result.summary, result.sentiment
    except ValidationError as e:
        return "Error parsing response", "Neutral"
    except Exception as e:
        return f"Error: {e}", "Neutral"


st.title("📞 Customer Call Transcript Analyzer (Groq-powered)")

st.write("Paste a transcript below and analyze it for summary and sentiment.")

transcript = st.text_area("Transcript", height=200)

if st.button("Analyze"):
    if not transcript.strip():
        st.error("⚠️ Please enter a transcript before analyzing.")
    else:
        summary, sentiment = analyze_with_groq(transcript)

    
        st.subheader("Original Transcript")
        st.write(clean_text(transcript))

        st.subheader("Summary")
        st.success(summary)

        st.subheader("Sentiment")
        s_lower = sentiment.lower()
        if s_lower == "positive":
            st.markdown(f"✅ **{sentiment}**")
        elif s_lower == "negative":
            st.markdown(f"❌ **{sentiment}**")
        else:
            st.markdown(f"😐 **{sentiment}**")

        
        file_exists = os.path.isfile("call_analysis.csv")
        with open("call_analysis.csv", "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Transcript", "Summary", "Sentiment"])
            writer.writerow([clean_text(transcript), summary, sentiment])

        st.info("✅ Analysis saved to **call_analysis.csv**")
