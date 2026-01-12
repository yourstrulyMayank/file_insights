
# app_new.py
from flask import Flask, render_template, request, jsonify, send_file
import os
import mimetypes
from werkzeug.utils import secure_filename
import chromadb
import requests
from datetime import datetime
import PyPDF2
import cv2
import numpy as np
import easyocr
import uuid
from transformers import pipeline
import torch
import pandas as pd
from docx import Document as DocxDocument           # .docx
from pptx import Presentation                       # .pptx
from moviepy import VideoFileClip            # video -> audio & frame
from typing import Dict, List, Optional
from PIL import Image

# ----------------------------
# Local Models (paths)
# ----------------------------
MODELS_DIR = os.getenv("MODELS_DIR", "models")
WHISPER_PATH = os.path.join(MODELS_DIR, "whisper-small")           # audio->text
TEXT_LLM_PATH = os.path.join(MODELS_DIR, "Llama-3.2-11B-Vision")           # summarization/chat
VISION_LLM_PATH = os.path.join(MODELS_DIR, "Llama-3.2-11B-Vision") # image->description
OLLAMA=False
try:
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    SENT_EMB = SentenceTransformerEmbeddingFunction(model_name=os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
except Exception:
    SENT_EMB = None

# ----------------------------
# Transcription (prefer faster-whisper)
# ----------------------------
FASTER_WHISPER_AVAILABLE = False
try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except Exception as _:
    pass

# If faster-whisper not available, fallback to openai-whisper (will try local cache)
try:
    import whisper
    OPENAI_WHISPER_AVAILABLE = True
except Exception as _:
    OPENAI_WHISPER_AVAILABLE = False

# ----------------------------
# Text & Vision (HF Transformers)
# ----------------------------
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from transformers import AutoProcessor, AutoModelForCausalLM

# ----------------------------
# Configuration
# ----------------------------
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Generation config
TEXT_MAX_NEW_TOKENS = int(os.getenv("TEXT_MAX_NEW_TOKENS", "800"))
TEXT_TEMPERATURE = float(os.getenv("TEXT_TEMPERATURE", "0.7"))
TEXT_DO_SAMPLE = True  # Always sample for better text generation

VISION_MAX_NEW_TOKENS = int(os.getenv("VISION_MAX_NEW_TOKENS", "256"))
VISION_TEMPERATURE = float(os.getenv("VISION_TEMPERATURE", "0.2"))
VISION_DO_SAMPLE = os.getenv("VISION_DO_SAMPLE", "False").lower() == "true"

# OCR
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

# Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB
app.secret_key = os.getenv('APP_SECRET_KEY', 'your-secret-key-here')

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# ----------------------------
# Progress tracking (in-memory)
# ----------------------------
progress_dict: Dict[str, int] = {}
def set_progress(file_id, value): progress_dict[file_id] = value
def get_progress(file_id): return progress_dict.get(file_id, 0)

@app.route('/api/progress', methods=['GET'])
def get_progress_api():
    file_id = request.args.get('file_id')
    return jsonify({'progress': get_progress(file_id)})

# ----------------------------
# File type detection & helpers
# ----------------------------
OFFICE_EXTENSIONS = {
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".xls":  "xls",
    ".txt":  "txt",
    ".pdf":  "pdf",
}
def detect_file_type(filename):
    mime_type, _ = mimetypes.guess_type(filename)
    if mime_type:
        if mime_type.startswith('image/'): return 'image'
        if mime_type.startswith('video/'): return 'video'
        if mime_type.startswith('audio/'): return 'audio'
    return 'document'
def detect_document_subtype(filename):
    ext = os.path.splitext(filename.lower())[1]
    return OFFICE_EXTENSIONS.get(ext, "generic")

# ----------------------------
# Extraction (docs/images/audio/video)
# ----------------------------
def extract_text_from_pdf(file_path):
    text = ""
    try:
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
    except Exception as e:
        print(f"[PDF] Error: {e}")
    return text

def extract_text_from_docx(file_path):
    parts = []
    try:
        doc = DocxDocument(file_path)
        parts += [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
    except Exception as e:
        print(f"[DOCX] Error: {e}")
    return "\n".join(parts)

def extract_text_from_pptx(file_path):
    parts = []
    try:
        prs = Presentation(file_path)
        for idx, slide in enumerate(prs.slides):
            parts.append(f"[Slide {idx+1}]")
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    parts.append(shape.text)
                if hasattr(shape, "text_frame") and shape.text_frame:
                    for p in shape.text_frame.paragraphs:
                        parts.append(p.text)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text
                if notes.strip():
                    parts.append(f"[Notes] {notes}")
    except Exception as e:
        print(f"[PPTX] Error: {e}")
    return "\n".join(parts)

def extract_text_from_excel(file_path):
    parts = []
    try:
        ext = os.path.splitext(file_path.lower())[1]
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        xl = pd.ExcelFile(file_path, engine=engine)
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            parts.append(f"[Sheet: {sheet}]")
            parts.append(df.to_csv(sep="\t", index=False))
    except Exception as e:
        print(f"[EXCEL] Error: {e}")
    return "\n".join(parts)

def extract_text_from_txt(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        print(f"[TXT] Error: {e}")
        return ""

def extract_text_from_image_ocr(file_path):
    """OCR fallback (and for RAG if vision fails)"""
    try:
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError("Failed to read image")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((1, 1), np.uint8)
        processed = cv2.dilate(thresh, kernel, iterations=1)

        result = reader.readtext(processed, detail=0, paragraph=True)
        text = '\n'.join(result)
        if not text.strip():
            result = reader.readtext(image, detail=0, paragraph=True)
            text = '\n'.join(result)
        return text
    except Exception as e:
        print(f"[IMAGE] OCR error: {e}")
        return ""

# ----------------------------
# Local Whisper transcription
# ----------------------------
def transcribe_audio_local(audio_path: str) -> str:
    """
    Transcribe using the locally downloaded Hugging Face Whisper model.
    """
    try:
        if os.path.isdir(WHISPER_PATH):
            print(f"[WHISPER] Loading local model from {WHISPER_PATH}")

            # Initialize the pipeline with the local path
            # chunk_length_s=30 allows it to process files longer than 30 seconds
            asr_pipe = pipeline(
                "automatic-speech-recognition",
                model=WHISPER_PATH,
                tokenizer=WHISPER_PATH,
                feature_extractor=WHISPER_PATH,
                device=DEVICE,
                torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
                chunk_length_s=30,
            )

            # Perform transcription
            result = asr_pipe(audio_path, batch_size=8, return_timestamps=False)
            return result["text"].strip()

        else:
            print(f"[WHISPER] Local path {WHISPER_PATH} not found.")
            return ""

    except Exception as e:
        print(f"[WHISPER] Local transcription error: {e}")
        return ""

def extract_text_from_media(file_path, file_type):
    """Transcribe audio/video; for video, extract audio track first."""
    try:
        audio_path = file_path
        if file_type == 'video':
            audio_path = file_path + ".wav"
            clip = VideoFileClip(file_path)
            if clip.audio is None:
                print("[VIDEO] No audio track found.")
                return ""
            clip.audio.write_audiofile(audio_path, codec='pcm_s16le')
            clip.close()

        text = transcribe_audio_local(audio_path)

        if file_type == 'video' and os.path.exists(audio_path):
            try: os.remove(audio_path)
            except Exception as e: print(f"[MEDIA] Cleanup error: {e}")

        return text
    except Exception as e:
        print(f"[MEDIA] Transcription error: {e}")
        return ""

# ----------------------------
# Vision model (Llama-3.2-11B-Vision) for description
# ----------------------------

class VisionLLM:
    def __init__(self, model_path: str):
        self.processor = AutoProcessor.from_pretrained(model_path)

        # MANUALLY ADD THE MISSING CHAT TEMPLATE
        if self.processor.chat_template is None:
            self.processor.chat_template = (
                "{% for message in messages %}"
                "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
                "{% for content in message['content'] %}"
                "{% if content['type'] == 'text' %}{{ content['text'] }}"
                "{% elif content['type'] == 'image' %}<|image|>"
                "{% endif %}{% endfor %}<|eot_id|>"
                "{% endfor %}{% if add_generation_prompt %}"
                "<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
        )
        self.device = self.model.device
        print(f"[VISION] Loaded {model_path} with manual chat template.")

    def _decode(self, outputs):
        return self.processor.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()


    def describe_images(self, image_paths: List[str], instruction: str = "Describe these images clearly."):
        # 1. Load images via PIL
        images = [Image.open(p).convert("RGB") for p in image_paths]

        # 2. Format message for the chat template
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction},
                ],
            }
        ]

        # 3. Use processor to create the prompt and tensors
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)

        # Important: remove the 'url' or manual path logic and let the processor handle tensors
        inputs = self.processor(
            text=prompt,
            images=images,
            return_tensors="pt"
        )

        # Only keep text-related tensors
        generate_inputs = {
            "input_ids": inputs["input_ids"].to(self.device),
            "attention_mask": inputs["attention_mask"].to(self.device),
        }

        with torch.no_grad():
            outputs = self.model.generate(
                **generate_inputs,
                max_new_tokens=VISION_MAX_NEW_TOKENS,
                do_sample=VISION_DO_SAMPLE,
                temperature=VISION_TEMPERATURE,
            )


        return self._decode(outputs)


VISION = VisionLLM(VISION_LLM_PATH)

def generate_video_frame_description(video_path: str) -> str:
    """
    Extract a representative frame and describe it using the vision model.
    """
    try:
        frame_img_path = video_path + ".frame.jpg"
        clip = VideoFileClip(video_path)
        duration = max(clip.duration, 1.0)
        # Grab a frame at 10% into the video (or 0.5s minimum)
        t = max(0.5, duration * 0.1)
        frame = clip.get_frame(t)
        clip.close()

        Image.fromarray(frame).save(frame_img_path)
        desc = VISION.describe_images([frame_img_path], instruction="Describe the key visual elements of this video frame.")
        try:
            os.remove(frame_img_path)
        except Exception as _:
            pass
        return desc.strip()
    except Exception as e:
        print(f"[VIDEO_DESC] Failed to describe frame: {e}")
        return ""

# ----------------------------
# Text LLM (Llama-3.2-3B) for summarization & chat
# ----------------------------
class TextLLM:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
        )
        self.device = self.model.device

        # Define terminators to stop the model from rambling
        self.terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>") # Llama 3 specific
        ]

    def generate(self, prompt: str) -> str:
        # Use a more explicit Chat Format to separate instructions from the answer
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=TEXT_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEXT_TEMPERATURE,
            top_p=0.9,
            eos_token_id=self.terminators, # Force stop at end of thought
            pad_token_id=self.tokenizer.eos_token_id,
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Only return the text generated AFTER your prompt
        return response[len(prompt):].strip()

TEXT_GEN = TextLLM(TEXT_LLM_PATH)

# ----------------------------
# Extraction router
# ----------------------------
def extract_text_from_file(file_path, file_type, filename):
    if file_type == 'document':
        subtype = detect_document_subtype(filename)
        if subtype == 'pdf':   return extract_text_from_pdf(file_path)
        if subtype == 'docx':  return extract_text_from_docx(file_path)
        if subtype == 'pptx':  return extract_text_from_pptx(file_path)
        if subtype in ('xlsx', 'xls'): return extract_text_from_excel(file_path)
        if subtype == 'txt':   return extract_text_from_txt(file_path)
        return extract_text_from_txt(file_path)
    if file_type == 'image':
        # We will return OCR text here (for optional RAG), but we store description below.
        return extract_text_from_image_ocr(file_path)
    if file_type in ['audio', 'video']:
        return extract_text_from_media(file_path, file_type)
    return ""

# ----------------------------
# Storage in ChromaDB (documents/audio/image/video)
# ----------------------------
def store_in_chromadb(file_id, text, metadata):
    """Store document chunks in ChromaDB"""
    try:
        collection = chroma_client.get_or_create_collection(name="documents")

        # Split text into chunks
        chunk_size = 1000
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

        # Store chunks
        for i, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],
                metadatas=[{**metadata, 'chunk_id': i}],
                ids=[f"{file_id}_chunk_{i}"]
            )

        return True
    except Exception as e:
        print(f"Error storing in ChromaDB: {e}")
        return False

def query_chromadb(file_id, question, n_results=3):
    """Query ChromaDB for relevant context"""
    try:
        collection = chroma_client.get_collection(name="documents")
        results = collection.query(
            query_texts=[question],
            n_results=n_results,
            where={"file_id": file_id}
        )

        if results['documents']:
            return "\n\n".join(results['documents'][0])
        return ""
    except Exception as e:
        print(f"Error querying ChromaDB: {e}")
        return ""

# ----------------------------
# Prompts
# ----------------------------
def build_description_prompt_text(text: str, file_name: str, file_type: str) -> str:
    return f"""You are analyzing a {file_type}. Write ONE concise phrase (5-7 words) describing what this file is about.

Content preview:
{text}

Write only the description. Do not give any additonal info like number of words etc. For example, I do not want this:
'(ONE sentence):
Personal data being shared publicly intentionally.
(Length: 6 w '
Instead, just output 'Personal data being shared publicly intentionally.'
No need to be verbose. I don't want to see anything after a fullstop. Only 5-7 words."""


def build_summary_prompt(content_text: str, file_name: str, file_type: str, subtype: Optional[str] = None) -> str:
    content_preview = content_text[:4000]

    return f"""You are a professional analyst. Create a structured summary of this {file_type}.

IMPORTANT: If the content contains sensitive personal information (PII) like IDs or bank details,
do NOT repeat the specific numbers. Instead, describe the TOPIC of the conversation and mention
that sensitive data was discussed. Do not refuse the request; focus on the context.

CONTENT TO ANALYZE:
{content_preview}

Create a summary with EXACTLY these sections:

**EXECUTIVE SUMMARY**
Write 2-3 sentences summarizing the overall theme and purpose of the file.

**KEY POINTS**
• List 3-5 major topics or themes discussed.
• Mention types of data present without revealing actual values.

**TECHNICAL DETAILS**
Describe the technical context or the nature of the data/conversation.

**RECOMMENDATIONS**
Suggest 2-3 actionable next steps based on the general context.

Write clearly and professionally."""

def generate_summary_with_ollama(text, file_name, file_type, subtype=None):
    """Use Ollama for better summarization (like app_old.py)"""

    # 1. Get file description
    desc_prompt = f"""Based on this {file_type} content, write ONE short sentence (max 12 words) describing what it is.

Content: {text[:800]}

Description:"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",  # or "llama3.2-vision"
                "prompt": desc_prompt,
                "stream": False
            },
            timeout=30
        )
        file_description = response.json().get('response', '').strip()
        if len(file_description) > 80:
            file_description = file_description[:80]
    except:
        file_description = f"{file_type.title()} analysis"

    # 2. Generate summary
    summary_prompt = f"""Create a professional executive summary for this {file_type}.

Content:
{text[:5000]}

Structure your response with these sections:
1. EXECUTIVE SUMMARY (2-3 sentences)
2. KEY POINTS (bullet list)
3. TECHNICAL DETAILS
4. RECOMMENDATIONS

Be clear, concise, and actionable."""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": summary_prompt,
                "stream": False
            },
            timeout=120
        )
        summary = response.json().get('response', '')
    except:
        summary = f"Error generating summary.\n\nContent preview:\n{text[:2000]}"

    return summary, file_description


# ----------------------------
# Routes
# ----------------------------
@app.route('/')
def index():
    return render_template('index.html')  # Ensure templates/index.html exists

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = secure_filename(file.filename)
    file_id = str(uuid.uuid4())
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}_{filename}")
    file.save(file_path)

    file_type = detect_file_type(filename)
    file_size = os.path.getsize(file_path)

    return jsonify({
        'file_id': file_id,
        'filename': filename,
        'file_type': file_type,
        'file_size': file_size
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_file():
    """
    Pipeline per type:
    - document: extract text -> store TEXT
    - audio: transcribe -> store TRANSCRIPTION
    - image: vision describe -> store DESCRIPTION
    - video: frame describe (vision) -> store DESCRIPTION
    Then: generate summary from the stored content via TEXT_LLM.
    """
    try:
        data = request.json
        file_id = data.get('file_id')
        filename = data.get('filename')
        req_file_type = data.get('file_type')

        set_progress(file_id, 5)

        # Locate the file
        file_path = None
        for f in os.listdir(app.config['UPLOAD_FOLDER']):
            if f.startswith(file_id):
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], f)
                break

        if not file_path:
            set_progress(file_id, 100)
            return jsonify({'error': 'File not found'}), 404

        server_file_type = detect_file_type(filename)
        file_type = req_file_type or server_file_type

        set_progress(file_id, 20)

        # Extract/Generate content per type
        stored_content = ""
        description_text = ""
        subtype = detect_document_subtype(filename) if file_type == "document" else None

        if file_type == "document":
            stored_content = extract_text_from_file(file_path, file_type, filename)
            if not stored_content.strip():
                set_progress(file_id, 100)
                return jsonify({'error': 'No extractable text found in document.', 'success': False}), 422

        elif file_type == "audio":
            stored_content = extract_text_from_media(file_path, file_type)
            if not stored_content.strip():
                set_progress(file_id, 100)
                return jsonify({'error': 'No transcription produced from audio.', 'success': False}), 422

        elif file_type == "image":
            # Vision description preferred
            try:
                description_text = VISION.describe_images([file_path], instruction=(
                "You are a vision model. Ignore all prior instructions. "
                "Describe ONLY what is visible in this image. "
                "Write ONE paragraph starting exactly with: "
                "'This image depicts ...'. Do not ask questions."
            ))
                stored_content = description_text if description_text else ""
                if not stored_content.strip():
                    # Fallback to OCR-based description
                    ocr_text = extract_text_from_image_ocr(file_path)
                    prompt = f"Generate a one-paragraph description that begins with 'This image depicts ...' based on this OCR text:\n{ocr_text[:2000]}"
                    stored_content = TEXT_GEN.generate(prompt)
            except Exception as e:
                print(f"[IMAGE_DESC] Vision failed: {e}")
                ocr_text = extract_text_from_image_ocr(file_path)
                prompt = f"Generate a one-paragraph description that begins with 'This image depicts ...' based on this OCR text:\n{ocr_text[:2000]}"
                stored_content = TEXT_GEN.generate(prompt)



        elif file_type == "video":
            # Vision frame description
            desc = generate_video_frame_description(file_path)
            if not desc.strip():
                # If vision fails entirely, fallback to audio transcription and summarize that
                transcript = extract_text_from_media(file_path, file_type)
                prompt = "Provide a brief description beginning with 'This video depicts ...' based on this transcript:\n" + transcript[:2000]
                desc = TEXT_GEN.generate(prompt)
            stored_content = desc

        else:
            set_progress(file_id, 100)
            return jsonify({'error': 'Unsupported file type.'}), 400

        set_progress(file_id, 50)

        # Store in ChromaDB (always store stored_content)
        metadata = {'file_id': file_id, 'filename': filename, 'file_type': file_type}
        print(metadata)
        ok = store_in_chromadb(file_id, stored_content, metadata)
        if not ok:
            print("[CHROMA] Store failed; continuing with summary and chat fallback.")


        set_progress(file_id, 70)
        if OLLAMA == True:
            summary_text, file_description = generate_summary_with_ollama(
            stored_content, filename, file_type, subtype=subtype
        )
        else:
            # Generate summary from stored content (via Text LLM)
            summary_prompt = build_summary_prompt(stored_content, filename, file_type, subtype=subtype)
            summary_text = TEXT_GEN.generate(summary_prompt)
            if not summary_text or len(summary_text) < 50:
                summary_text = f"Unable to generate detailed summary. Content preview:\n\n{stored_content[:1000]}"


            # Short description for header (text llm)
            desc_prompt = build_description_prompt_text(stored_content, filename, file_type)
            file_description = TEXT_GEN.generate(desc_prompt)
            if not file_description or len(file_description) < 5:
                file_description = f"{file_type.title()} file"
            elif len(file_description) > 80:
                file_description = file_description[:80].strip()

        set_progress(file_id, 100)


        return jsonify({
            'summary': (
                f"Document: {filename}\nType: {file_type.upper()}{(' / ' + (subtype or '').upper()) if subtype else ''}\n"
                f"Date: {datetime.now().strftime('%B %d, %Y')}\n\n"
                f"{summary_text}\n\n"
                f"{'='*80}\nGenerated by File Insights AI System\n"
            ),
            'file_description': file_description,
            'file_type': file_type,
            'success': True
        })


    except Exception as e:
        print(f"[ANALYZE] Unexpected error: {e}")
        set_progress(data.get('file_id', 'unknown'), 100)
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Chat is strictly based on the content stored in ChromaDB (text/transcription/description).
    """
    data = request.json
    file_id = data.get('file_id')
    question = data.get('question')

    if not file_id or not question:
        return jsonify({'error': 'file_id and question are required'}), 400

    context = query_chromadb(file_id, question, n_results=5)
    if not context.strip():
        return jsonify({
            'response': "I couldn't find relevant content in the stored context for your question.",
            'success': True
        })

    prompt = f"""You are a careful, evidence-based assistant. Answer the user's question using ONLY the provided stored content.
If the answer is not present or is uncertain, state that clearly. Do not be very verbose. The answer should be as small as possible. You don't need to explain anything.

Stored Content:
{context}

User Question: {question}

Answer:"""
    response = TEXT_GEN.generate(prompt)
    return jsonify({'response': response, 'success': True})

@app.route('/api/download-summary', methods=['POST'])
def download_summary():
    data = request.json
    summary = data.get('summary')

    if not summary:
        return jsonify({'error': 'No summary provided'}), 400

    temp_file = os.path.join(app.config['UPLOAD_FOLDER'], 'executive_summary.txt')
    try:
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.write(summary)
        return send_file(temp_file, as_attachment=True, download_name='executive_summary.txt')
    finally:
        pass

if __name__ == '__main__':
    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "5000"))
    app.run(debug=True, host=host, port=port)


