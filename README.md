# Multimodal Audio Generation

A framework for multimodal generative AI models for audio synthesis and understanding.

## Setup

```bash
# Clone the repository
git clone https://github.com/your-repo/multimodal-audio-gen.git
cd multimodal-audio-gen

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## Usage

### Text-to-Audio Generation

```python
from multimodal_audio import TextToAudio

model = TextToAudio()

audio = model.generate(
    text="A gentle piano melody with birds singing",
    duration=10.0,
    guidance_scale=4.0
)

# Save output
import torchaudio
torchaudio.save("output.wav", audio, 22050)
```

### Audio Style Transfer

```python
from multimodal_audio import AudioStyleTransfer
from multimodal_audio.processors import AudioProcessor

model = AudioStyleTransfer()
processor = AudioProcessor()

content, sr = processor.load_audio("content.wav")
style, sr = processor.load_audio("style.wav")

stylized = model.transfer(content, style)
```

### Multimodal Encoder

```python
from multimodal_audio import MultimodalEncoder

encoder = MultimodalEncoder()

audio_emb = encoder.encode_audio(audio_tensor)
text_emb = encoder.encode_text("A dog barking")

similarity = encoder.compute_similarity(audio_emb, text_emb)
```

## Web Demo

```bash
cd demo
python app.py
```

Open http://localhost:7860 in your browser.

## Training

```bash
# Text-to-Audio
python scripts/train.py --model text_to_audio --data_dir ./data --epochs 100

# Style Transfer
python scripts/train.py --model style_transfer --data_dir ./data --epochs 200
```

See `configs/` for detailed configuration options.

## Project Structure

```
├── src/multimodal_audio/
│   ├── models/          # Generation models
│   ├── processors/      # Audio processing
│   └── multimodal/      # Cross-modal components
├── demo/                # Gradio web interface
├── scripts/             # Training scripts
├── configs/             # YAML configurations
└── notebooks/           # Examples
```

## License

MIT
