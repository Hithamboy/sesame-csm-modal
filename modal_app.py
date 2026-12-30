import io
import modal

app = modal.App("sesame-csm-1b")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch",
        "torchaudio",
        "transformers>=4.52.1",
        "accelerate",
        "soundfile",
        "fastapi",
        "uvicorn",
        "pydantic",
    )
)


@app.cls(
    image=image,
    gpu="T4",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=300,
    timeout=600,
)
class SesameCSM:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoProcessor, CsmForConditionalGeneration

        self.device = "cuda"
        self.processor = AutoProcessor.from_pretrained("sesame/csm-1b")
        self.model = CsmForConditionalGeneration.from_pretrained(
            "sesame/csm-1b", torch_dtype=torch.bfloat16
        ).to(self.device)

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, Response
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel
        import soundfile as sf

        api = FastAPI()
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

        class HistoryItem(BaseModel):
            speaker: str = "0"
            text: str

        class GenerateRequest(BaseModel):
            text: str
            speaker: str = "0"
            history: list[HistoryItem] = []
            max_new_tokens: int = 250

        @api.get("/health")
        def health():
            return {
                "status": "ok",
                "provider": "cloud",
                "model": "sesame/csm-1b",
                "device": "cuda",
            }

        @api.post("/generate")
        def generate(req: GenerateRequest):
            conversation = [
                {"role": str(h.speaker), "content": [{"type": "text", "text": h.text}]}
                for h in req.history
            ]
            conversation.append(
                {"role": str(req.speaker), "content": [{"type": "text", "text": req.text}]}
            )
            inputs = self.processor.apply_chat_template(
                conversation, tokenize=True, return_dict=True
            ).to(self.device)
            audio = self.model.generate(
                **inputs, output_audio=True, max_new_tokens=req.max_new_tokens
            )
            waveform = audio[0].float().cpu().numpy()
            buf = io.BytesIO()
            sf.write(buf, waveform, self.processor.feature_extractor.sampling_rate, format="WAV")
            return Response(content=buf.getvalue(), media_type="audio/wav")

        return api
