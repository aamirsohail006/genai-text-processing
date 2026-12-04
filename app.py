import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from autocorrect import Speller

# Page config
st.set_page_config(page_title="GenAI Text Processing", page_icon="🌍", layout="wide")
st.title("🌍 Multilingual Generative AI Assistant")
st.caption("Generation | Summarisation | Translation — Prototype by Aamir, Abhay, Bhavishya")

# Spell checker
@st.cache_resource
def get_speller():
    return Speller(lang='en')

# Models (cached so they load once)
@st.cache_resource
def load_gen():
    tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
    mod = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return tok, mod

@st.cache_resource
def load_sum():
    tok = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
    mod = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")
    return tok, mod

@st.cache_resource
def load_trans():
    tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
    mod = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
    return tok, mod

# Sidebar
task = st.sidebar.selectbox(
    "Select Task",
    ["Text Generation", "Text Summarisation", "Translation (EN → HI)"]
)
length = st.sidebar.radio("Output Length", ["Short", "Medium", "Long"], index=1)
fix_typos = st.sidebar.checkbox("Auto-correct typos", value=True)

# Main input
user_input = st.text_area("Enter your text:", height=150, placeholder="Type or paste here...")

if st.button("🚀 Run AI", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        text = user_input.strip()
        
        # Typo correction
        if fix_typos:
            fixed = get_speller()(text)
            if fixed != text:
                st.info(f"📝 Corrected input: {fixed}")
                text = fixed
        
        with st.spinner("Processing..."):
            try:
                if task == "Text Generation":
                    tok, mod = load_gen()
                    tokens = {"Short": 100, "Medium": 250, "Long": 400}[length]
                    min_t = {"Short": 30, "Medium": 80, "Long": 150}[length]
                    prompt = f"Explain the following topic in a {length.lower()} paragraph: {text}"
                    inp = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
                    out = mod.generate(
                        **inp, max_length=tokens, min_length=min_t,
                        do_sample=True, temperature=0.7, top_p=0.9,
                        repetition_penalty=1.3
                    )
                    st.success("### ✍️ Generated Text")
                    st.write(tok.decode(out[0], skip_special_tokens=True))

                elif task == "Text Summarisation":
                    tok, mod = load_sum()
                    max_l = {"Short": 60, "Medium": 120, "Long": 200}[length]
                    inp = tok(text, return_tensors="pt", max_length=1024, truncation=True)
                    out = mod.generate(inp["input_ids"], max_length=max_l, min_length=20, num_beams=4)
                    st.success("### 📋 Summary")
                    st.write(tok.decode(out[0], skip_special_tokens=True))

                elif task == "Translation (EN → HI)":
                    tok, mod = load_trans()
                    inp = tok(text, return_tensors="pt", truncation=True, max_length=512)
                    out = mod.generate(**inp)
                    st.success("### 🌐 Hindi Translation")
                    st.write(tok.decode(out[0], skip_special_tokens=True))
            except Exception as e:
                st.error(f"Error: {e}")

st.markdown("---")
st.caption("Academic prototype — outputs require human review.")
