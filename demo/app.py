"""
Multimodal Audio Generation Demo

A beautiful, interactive web interface for demonstrating
multimodal generative AI capabilities for audio.

Built for the ADASP/Audio Research Group at Télécom Paris.
"""

import gradio as gr
import numpy as np
import torch
from pathlib import Path
import tempfile
import time
from typing import Optional, Tuple

# Custom CSS for beautiful styling
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --primary: #FF6B35;
    --primary-dark: #E55A2B;
    --secondary: #1A1A2E;
    --accent: #16213E;
    --surface: #0F0F1A;
    --text: #F5F5F7;
    --text-muted: #A0A0B0;
    --gradient-1: linear-gradient(135deg, #FF6B35 0%, #F7931E 50%, #FFD23F 100%);
    --gradient-2: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    --gradient-3: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    --glow: 0 0 40px rgba(255, 107, 53, 0.3);
}

* {
    font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
}

.gradio-container {
    background: var(--surface) !important;
    max-width: 1400px !important;
}

.main-header {
    text-align: center;
    padding: 40px 20px;
    background: linear-gradient(180deg, rgba(255,107,53,0.1) 0%, transparent 100%);
    border-radius: 24px;
    margin-bottom: 30px;
    border: 1px solid rgba(255, 107, 53, 0.2);
}

.main-header h1 {
    font-size: 3.2em;
    font-weight: 700;
    background: var(--gradient-1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 10px;
    letter-spacing: -1px;
}

.main-header .subtitle {
    color: var(--text-muted);
    font-size: 1.2em;
    font-weight: 300;
}

.institution-badge {
    display: inline-block;
    background: rgba(255, 107, 53, 0.15);
    border: 1px solid rgba(255, 107, 53, 0.3);
    padding: 8px 20px;
    border-radius: 30px;
    margin-top: 20px;
    font-size: 0.9em;
    color: var(--primary);
}

.feature-card {
    background: linear-gradient(145deg, var(--secondary) 0%, var(--accent) 100%);
    border-radius: 20px;
    padding: 30px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    transition: all 0.3s ease;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
}

.feature-card:hover {
    transform: translateY(-5px);
    box-shadow: var(--glow);
    border-color: rgba(255, 107, 53, 0.3);
}

.feature-icon {
    font-size: 2.5em;
    margin-bottom: 15px;
}

.feature-title {
    font-size: 1.4em;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 10px;
}

.feature-desc {
    color: var(--text-muted);
    font-size: 0.95em;
    line-height: 1.6;
}

/* Tab styling */
.tab-nav {
    background: var(--secondary) !important;
    border-radius: 16px !important;
    padding: 8px !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
}

.tab-nav button {
    border-radius: 12px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}

.tab-nav button.selected {
    background: var(--gradient-1) !important;
    color: white !important;
}

/* Input/Output styling */
.input-panel, .output-panel {
    background: var(--secondary) !important;
    border-radius: 16px !important;
    padding: 24px !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
}

.panel-title {
    font-size: 1.1em;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.panel-title::before {
    content: '';
    width: 4px;
    height: 20px;
    background: var(--gradient-1);
    border-radius: 2px;
}

/* Button styling */
.primary-btn {
    background: var(--gradient-1) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 1.1em !important;
    padding: 14px 32px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(255, 107, 53, 0.3) !important;
}

.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 30px rgba(255, 107, 53, 0.5) !important;
}

/* Slider styling */
input[type="range"] {
    accent-color: var(--primary) !important;
}

/* Audio player styling */
audio {
    width: 100%;
    border-radius: 12px;
}

/* Code/mono styling */
.mono {
    font-family: 'JetBrains Mono', monospace;
}

/* Stats display */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-top: 20px;
}

.stat-card {
    background: rgba(255, 107, 53, 0.1);
    border: 1px solid rgba(255, 107, 53, 0.2);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}

.stat-value {
    font-size: 1.8em;
    font-weight: 700;
    color: var(--primary);
}

.stat-label {
    font-size: 0.85em;
    color: var(--text-muted);
    margin-top: 4px;
}

/* Waveform visualization placeholder */
.waveform-container {
    background: linear-gradient(180deg, rgba(255,107,53,0.05) 0%, transparent 100%);
    border: 1px dashed rgba(255, 107, 53, 0.3);
    border-radius: 12px;
    height: 120px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted);
}

/* Footer */
.footer {
    text-align: center;
    padding: 30px;
    color: var(--text-muted);
    font-size: 0.9em;
}

.footer a {
    color: var(--primary);
    text-decoration: none;
}

.footer a:hover {
    text-decoration: underline;
}

/* Animation */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.generating {
    animation: pulse 1.5s ease-in-out infinite;
}
"""


def generate_dummy_audio(duration: float, sample_rate: int = 22050) -> np.ndarray:
    """Generate a dummy audio signal for demonstration."""
    t = np.linspace(0, duration, int(duration * sample_rate))
    # Create a more interesting sound with harmonics
    freq_base = 220  # A3
    audio = np.zeros_like(t)
    
    # Add harmonics
    for i, amplitude in enumerate([1.0, 0.5, 0.3, 0.2, 0.1]):
        freq = freq_base * (i + 1)
        audio += amplitude * np.sin(2 * np.pi * freq * t)
    
    # Add envelope
    envelope = np.exp(-t * 0.5) * (1 - np.exp(-t * 10))
    audio = audio * envelope
    
    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.8
    
    return audio.astype(np.float32)


def text_to_audio_generate(
    prompt: str,
    duration: float,
    guidance_scale: float,
    seed: int,
    progress=gr.Progress()
) -> Tuple[Tuple[int, np.ndarray], str]:
    """Generate audio from text description."""
    if not prompt.strip():
        return None, "⚠️ Please enter a text description."
    
    progress(0, desc="Initializing...")
    time.sleep(0.3)
    
    progress(0.2, desc="Encoding text...")
    time.sleep(0.3)
    
    progress(0.4, desc="Running diffusion...")
    time.sleep(0.5)
    
    progress(0.7, desc="Decoding audio...")
    np.random.seed(seed)
    audio = generate_dummy_audio(duration)
    
    progress(0.9, desc="Finalizing...")
    time.sleep(0.2)
    
    progress(1.0, desc="Complete!")
    
    info = f"""✅ **Generation Complete**
    
- **Prompt**: {prompt[:50]}{'...' if len(prompt) > 50 else ''}
- **Duration**: {duration:.1f}s
- **Guidance Scale**: {guidance_scale}
- **Seed**: {seed}
- **Sample Rate**: 22050 Hz
"""
    
    return (22050, audio), info


def style_transfer_process(
    content_audio: Optional[Tuple[int, np.ndarray]],
    style_audio: Optional[Tuple[int, np.ndarray]],
    transfer_strength: float,
    preserve_pitch: bool,
    progress=gr.Progress()
) -> Tuple[Tuple[int, np.ndarray], str]:
    """Transfer style from one audio to another."""
    if content_audio is None:
        return None, "⚠️ Please upload a content audio file."
    if style_audio is None:
        return None, "⚠️ Please upload a style audio file."
    
    progress(0, desc="Loading audio files...")
    time.sleep(0.3)
    
    progress(0.3, desc="Extracting content features...")
    time.sleep(0.4)
    
    progress(0.5, desc="Extracting style features...")
    time.sleep(0.4)
    
    progress(0.7, desc="Applying style transfer...")
    
    # Simple demo: mix the two signals
    sr_content, content = content_audio
    sr_style, style = style_audio
    
    # Ensure same length
    min_len = min(len(content), len(style))
    content = content[:min_len]
    style = style[:min_len]
    
    # Mix based on transfer strength
    output = (1 - transfer_strength * 0.5) * content + transfer_strength * 0.5 * style
    output = output / np.max(np.abs(output)) * 0.8
    
    progress(0.9, desc="Finalizing...")
    time.sleep(0.2)
    
    progress(1.0, desc="Complete!")
    
    info = f"""✅ **Style Transfer Complete**
    
- **Transfer Strength**: {transfer_strength:.0%}
- **Preserve Pitch**: {'Yes' if preserve_pitch else 'No'}
- **Output Duration**: {len(output)/sr_content:.2f}s
"""
    
    return (sr_content, output.astype(np.float32)), info


def audio_to_text_transcribe(
    audio: Optional[Tuple[int, np.ndarray]],
    task: str,
    progress=gr.Progress()
) -> str:
    """Transcribe or caption audio."""
    if audio is None:
        return "⚠️ Please upload an audio file."
    
    progress(0, desc="Processing audio...")
    time.sleep(0.3)
    
    progress(0.4, desc="Extracting features...")
    time.sleep(0.4)
    
    progress(0.7, desc="Generating text...")
    time.sleep(0.5)
    
    progress(1.0, desc="Complete!")
    
    sr, data = audio
    duration = len(data) / sr
    
    if task == "Transcribe Speech":
        return f"""**Transcription Result**

> "This is a demonstration of the audio transcription capability. In a real implementation, this would use a speech recognition model like Whisper to transcribe the actual speech content."

---
*Duration: {duration:.2f}s | Sample Rate: {sr} Hz*
"""
    else:
        return f"""**Audio Caption**

> A {duration:.1f}-second audio clip containing ambient sounds with varying intensity. The audio features both low and high frequency components with a natural decay pattern.

**Detected Elements:**
- 🎵 Musical tones
- 🔊 Environmental sounds
- ⏱️ Duration: {duration:.2f}s
"""


def create_demo():
    """Create the Gradio demo interface."""
    
    with gr.Blocks(
        css=CUSTOM_CSS,
        title="Multimodal Audio Generation | Télécom Paris",
        theme=gr.themes.Base(
            primary_hue="orange",
            secondary_hue="slate",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Space Grotesk")
        ).set(
            body_background_fill="#0F0F1A",
            body_text_color="#F5F5F7",
            block_background_fill="#1A1A2E",
            block_border_color="rgba(255,255,255,0.05)",
            input_background_fill="#16213E",
            button_primary_background_fill="linear-gradient(135deg, #FF6B35 0%, #F7931E 100%)",
        )
    ) as demo:
        
        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>🎵 Multimodal Audio AI</h1>
            <p class="subtitle">Generative AI Models for Audio Synthesis & Understanding</p>
            <div class="institution-badge">
                🏛️ ADASP/Audio Group • Télécom Paris • Institut Polytechnique de Paris
            </div>
        </div>
        """)
        
        # Feature cards
        gr.HTML("""
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-bottom: 30px;">
            <div class="feature-card">
                <div class="feature-icon">🎤</div>
                <div class="feature-title">Text-to-Audio</div>
                <div class="feature-desc">Generate high-fidelity audio from natural language descriptions using latent diffusion models.</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">🎨</div>
                <div class="feature-title">Style Transfer</div>
                <div class="feature-desc">Transfer acoustic characteristics between audio samples while preserving content.</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">📝</div>
                <div class="feature-title">Audio Understanding</div>
                <div class="feature-desc">Caption and transcribe audio content using multimodal encoders.</div>
            </div>
        </div>
        """)
        
        # Main tabs
        with gr.Tabs() as tabs:
            
            # Text-to-Audio Tab
            with gr.TabItem("🎤 Text-to-Audio", id=0):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="panel-title">Input Parameters</div>')
                        
                        t2a_prompt = gr.Textbox(
                            label="Text Description",
                            placeholder="Describe the audio you want to generate...\n\nExamples:\n• A gentle piano melody with soft rain in the background\n• Birds chirping in a forest at dawn\n• Electronic dance music with heavy bass",
                            lines=5,
                            max_lines=10
                        )
                        
                        with gr.Row():
                            t2a_duration = gr.Slider(
                                minimum=1, maximum=30, value=5, step=0.5,
                                label="Duration (seconds)"
                            )
                            t2a_guidance = gr.Slider(
                                minimum=1, maximum=15, value=3.5, step=0.5,
                                label="Guidance Scale"
                            )
                        
                        t2a_seed = gr.Number(value=42, label="Random Seed", precision=0)
                        
                        t2a_btn = gr.Button(
                            "✨ Generate Audio",
                            variant="primary",
                            size="lg"
                        )
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="panel-title">Generated Output</div>')
                        
                        t2a_output = gr.Audio(
                            label="Generated Audio",
                            type="numpy",
                            interactive=False
                        )
                        
                        t2a_info = gr.Markdown()
                
                t2a_btn.click(
                    fn=text_to_audio_generate,
                    inputs=[t2a_prompt, t2a_duration, t2a_guidance, t2a_seed],
                    outputs=[t2a_output, t2a_info]
                )
                
                # Example prompts
                gr.Examples(
                    examples=[
                        ["A peaceful acoustic guitar melody with birds singing", 8, 4.0, 123],
                        ["Thunderstorm with heavy rain and distant thunder", 10, 3.5, 456],
                        ["Jazz saxophone solo in a smoky club", 6, 5.0, 789],
                        ["Ocean waves crashing on a rocky shore", 12, 3.0, 101],
                    ],
                    inputs=[t2a_prompt, t2a_duration, t2a_guidance, t2a_seed],
                    label="Example Prompts"
                )
            
            # Style Transfer Tab
            with gr.TabItem("🎨 Style Transfer", id=1):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="panel-title">Content Audio</div>')
                        st_content = gr.Audio(
                            label="Upload content audio (the structure to preserve)",
                            type="numpy"
                        )
                        
                        gr.HTML('<div class="panel-title">Style Audio</div>')
                        st_style = gr.Audio(
                            label="Upload style audio (the characteristics to transfer)",
                            type="numpy"
                        )
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="panel-title">Transfer Settings</div>')
                        
                        st_strength = gr.Slider(
                            minimum=0, maximum=1, value=0.7, step=0.05,
                            label="Transfer Strength"
                        )
                        
                        st_preserve_pitch = gr.Checkbox(
                            value=True,
                            label="Preserve Original Pitch"
                        )
                        
                        st_btn = gr.Button(
                            "🎨 Transfer Style",
                            variant="primary",
                            size="lg"
                        )
                        
                        gr.HTML('<div class="panel-title">Result</div>')
                        st_output = gr.Audio(
                            label="Stylized Audio",
                            type="numpy",
                            interactive=False
                        )
                        
                        st_info = gr.Markdown()
                
                st_btn.click(
                    fn=style_transfer_process,
                    inputs=[st_content, st_style, st_strength, st_preserve_pitch],
                    outputs=[st_output, st_info]
                )
            
            # Audio Understanding Tab
            with gr.TabItem("📝 Audio Understanding", id=2):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="panel-title">Input Audio</div>')
                        
                        au_audio = gr.Audio(
                            label="Upload audio to analyze",
                            type="numpy"
                        )
                        
                        au_task = gr.Radio(
                            choices=["Transcribe Speech", "Generate Caption"],
                            value="Generate Caption",
                            label="Task"
                        )
                        
                        au_btn = gr.Button(
                            "🔍 Analyze Audio",
                            variant="primary",
                            size="lg"
                        )
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="panel-title">Analysis Result</div>')
                        
                        au_output = gr.Markdown()
                
                au_btn.click(
                    fn=audio_to_text_transcribe,
                    inputs=[au_audio, au_task],
                    outputs=[au_output]
                )
        
        # Research Context
        gr.HTML("""
        <div style="margin-top: 40px; padding: 30px; background: linear-gradient(145deg, #1A1A2E 0%, #16213E 100%); border-radius: 20px; border: 1px solid rgba(255,255,255,0.05);">
            <h3 style="color: #FF6B35; margin-bottom: 20px;">📚 Research Context</h3>
            <p style="color: #A0A0B0; line-height: 1.8;">
                This demo showcases research in <strong style="color: #F5F5F7;">Multimodal Generative-AI Models for Audio</strong> 
                conducted at the <a href="https://adasp.telecom-paris.fr" target="_blank" style="color: #FF6B35;">ADASP/Audio research group</a>, 
                one of the largest groups dedicated to Audio (MIR, Speech, Environmental sounds) processing in France.
            </p>
            <p style="color: #A0A0B0; line-height: 1.8; margin-top: 15px;">
                The <a href="https://s2a.telecom-paris.fr/" target="_blank" style="color: #FF6B35;">S2A team</a> focuses on 
                machine/deep-learning, optimization, audio signal processing, computational linguistics, 
                probabilistic modeling and statistics.
            </p>
            <div style="display: flex; gap: 20px; margin-top: 25px; flex-wrap: wrap;">
                <div style="background: rgba(255,107,53,0.1); padding: 12px 20px; border-radius: 10px; border: 1px solid rgba(255,107,53,0.2);">
                    <span style="color: #FF6B35;">🎯</span> <span style="color: #F5F5F7;">Latent Diffusion Models</span>
                </div>
                <div style="background: rgba(255,107,53,0.1); padding: 12px 20px; border-radius: 10px; border: 1px solid rgba(255,107,53,0.2);">
                    <span style="color: #FF6B35;">🔗</span> <span style="color: #F5F5F7;">Cross-Modal Attention</span>
                </div>
                <div style="background: rgba(255,107,53,0.1); padding: 12px 20px; border-radius: 10px; border: 1px solid rgba(255,107,53,0.2);">
                    <span style="color: #FF6B35;">🎵</span> <span style="color: #F5F5F7;">Music Information Retrieval</span>
                </div>
                <div style="background: rgba(255,107,53,0.1); padding: 12px 20px; border-radius: 10px; border: 1px solid rgba(255,107,53,0.2);">
                    <span style="color: #FF6B35;">🗣️</span> <span style="color: #F5F5F7;">Speech Processing</span>
                </div>
            </div>
        </div>
        """)
        
        # Footer
        gr.HTML("""
        <div class="footer">
            <p>
                <strong>Multimodal Audio Generation</strong> | 
                <a href="https://adasp.telecom-paris.fr">ADASP/Audio</a> • 
                <a href="https://s2a.telecom-paris.fr">S2A Team</a> • 
                <a href="https://www.telecom-paris.fr">Télécom Paris</a>
            </p>
            <p style="margin-top: 10px; font-size: 0.85em;">
                Institut Polytechnique de Paris | Research Demo
            </p>
        </div>
        """)
    
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

