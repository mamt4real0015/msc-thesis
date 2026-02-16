"""
Generate M.Sc. Thesis Defense Presentation
Based on presentation_prompt.json specifications
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
import os

# Load presentation specifications
with open('presentation_prompt.json', 'r') as f:
    spec = json.load(f)

# Color palette from spec
COLORS = {
    'primary': RGBColor(30, 58, 138),      # #1E3A8A
    'secondary': RGBColor(59, 130, 246),   # #3B82F6
    'accent': RGBColor(239, 76, 68),       # #EF4444
    'success': RGBColor(16, 185, 129),     # #10B981
    'warning': RGBColor(245, 158, 11),     # #F59E0B
    'text_primary': RGBColor(31, 41, 55),  # #1F2937
    'text_secondary': RGBColor(107, 114, 128),  # #6B7280
}

# Create presentation
prs = Presentation()
prs.slide_width = Inches(13.333)  # 16:9 aspect ratio (1920x1080 @ 144 DPI)
prs.slide_height = Inches(7.5)

def hex_to_rgb(hex_color):
    """Convert hex color to RGB tuple"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def add_title_slide(content):
    """Slide 1: Title Slide"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # Gradient background (navy to blue)
    background = slide.background
    fill = background.fill
    fill.gradient()
    fill.gradient_angle = 90.0
    fill.gradient_stops[0].color.rgb = COLORS['primary']
    fill.gradient_stops[1].color.rgb = COLORS['secondary']

    # Title
    title_box = slide.shapes.add_textbox(
        Inches(0.5), Inches(2.0), Inches(12.333), Inches(1.5)
    )
    title_frame = title_box.text_frame
    title_frame.word_wrap = True
    p = title_frame.paragraphs[0]
    p.text = content['title']
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER

    # Subtitle
    subtitle_box = slide.shapes.add_textbox(
        Inches(0.5), Inches(3.6), Inches(12.333), Inches(0.6)
    )
    sub_frame = subtitle_box.text_frame
    p = sub_frame.paragraphs[0]
    p.text = content['subtitle']
    p.font.size = Pt(24)
    p.font.color.rgb = RGBColor(200, 220, 255)
    p.alignment = PP_ALIGN.CENTER

    # Author and details
    details = [
        content['author'],
        content['degree'],
        content['institution'],
        '',
        content['supervisor'],
        content['date']
    ]

    details_box = slide.shapes.add_textbox(
        Inches(0.5), Inches(4.8), Inches(12.333), Inches(2.0)
    )
    details_frame = details_box.text_frame
    for i, line in enumerate(details):
        if i > 0:
            details_frame.add_paragraph()
        p = details_frame.paragraphs[i]
        p.text = line
        p.font.size = Pt(18 if i < 3 else 16)
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER

    print("✓ Slide 1: Title Slide")

def add_section_divider(slide_num, content):
    """Section divider slides"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Background
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = COLORS['primary']

    # Large section number
    num_box = slide.shapes.add_textbox(
        Inches(1.0), Inches(2.5), Inches(4.0), Inches(2.0)
    )
    num_frame = num_box.text_frame
    p = num_frame.paragraphs[0]
    p.text = content['section_number']
    p.font.size = Pt(120)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER

    # Section title
    title_box = slide.shapes.add_textbox(
        Inches(5.5), Inches(3.0), Inches(7.0), Inches(1.5)
    )
    title_frame = title_box.text_frame
    p = title_frame.paragraphs[0]
    p.text = content['section_title']
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.LEFT

    print(f"✓ Slide {slide_num}: {content['section_title']}")

def add_content_slide(slide_num, title, content_items, citations=None):
    """Generic content slide with bullets"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # White background
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(255, 255, 255)

    # Title
    title_box = slide.shapes.add_textbox(
        Inches(0.5), Inches(0.3), Inches(12.0), Inches(0.8)
    )
    title_frame = title_box.text_frame
    p = title_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = COLORS['primary']

    # Content
    content_box = slide.shapes.add_textbox(
        Inches(0.8), Inches(1.3), Inches(11.5), Inches(4.8)
    )
    content_frame = content_box.text_frame
    content_frame.word_wrap = True

    for i, item in enumerate(content_items):
        if i > 0:
            content_frame.add_paragraph()
        p = content_frame.paragraphs[i]
        p.text = item
        p.font.size = Pt(20)
        p.font.color.rgb = COLORS['text_primary']
        p.level = 0
        p.space_before = Pt(10)

    # Citations footer
    if citations:
        cit_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(6.5), Inches(12.0), Inches(0.8)
        )
        cit_frame = cit_box.text_frame
        cit_frame.word_wrap = True
        for i, cit in enumerate(citations[:3]):  # Max 3 citations
            if i > 0:
                cit_frame.add_paragraph()
            p = cit_frame.paragraphs[i]
            p.text = cit
            p.font.size = Pt(10)
            p.font.color.rgb = COLORS['text_secondary']

    # Slide number
    slide_num_box = slide.shapes.add_textbox(
        Inches(12.0), Inches(7.0), Inches(1.0), Inches(0.3)
    )
    p = slide_num_box.text_frame.paragraphs[0]
    p.text = str(slide_num)
    p.font.size = Pt(12)
    p.font.color.rgb = COLORS['text_secondary']
    p.alignment = PP_ALIGN.RIGHT

    print(f"✓ Slide {slide_num}: {title}")

def generate_reality_gap_chart():
    """Generate Reality Gap bar chart (Slide 17)"""
    fig, ax = plt.subplots(figsize=(10, 6))

    labels = ['Standard Test\nAccuracy', 'Verified\nRobustness', 'Reality Gap']
    values = [100, 80, 20]
    colors = ['#10B981', '#3B82F6', '#EF4444']

    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=2)

    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{val}%', ha='center', va='bottom', fontsize=18, fontweight='bold')

    ax.set_ylabel('Percentage (%)', fontsize=16, fontweight='bold')
    ax.set_title('Accuracy vs. Verified Robustness (MNIST, ε=0.1)',
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Highlight the gap
    ax.axhspan(80, 100, alpha=0.2, color='red', label='Reality Gap')

    plt.tight_layout()
    plt.savefig('reality_gap_chart.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Generated: reality_gap_chart.png")

def generate_verification_summary_chart():
    """Generate verification results summary (Slide 20)"""
    fig, ax = plt.subplots(figsize=(8, 6))

    labels = ['Safe\n(UNSAT)', 'Unsafe\n(SAT)', 'Unknown']
    values = [8, 2, 0]
    colors = ['#10B981', '#EF4444', '#95a5a6']

    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=2)

    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                str(val), ha='center', va='bottom', fontsize=20, fontweight='bold')

    ax.set_ylabel('Number of Samples', fontsize=16, fontweight='bold')
    ax.set_title('MNIST Verification Results (N=10, ε=0.1)',
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_ylim(0, 10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('verification_summary.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Generated: verification_summary.png")

def generate_pipeline_diagram():
    """Generate End-to-End Pipeline diagram (Slide 12)"""
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis('off')

    stages = ['1. Train\nPyTorch', '2. Export\nONNX', '3. Define\nProperty',
              '4. Verify\nMarabou', '5. Analyze\nResults']
    colors_hex = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6']

    for i, (stage, color) in enumerate(zip(stages, colors_hex)):
        x = i * 2.2 + 0.5
        # Box
        rect = plt.Rectangle((x, 0.3), 1.8, 1.4,
                            facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        # Text
        ax.text(x + 0.9, 1.0, stage, ha='center', va='center',
                fontsize=14, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0))
        # Arrow
        if i < len(stages) - 1:
            ax.arrow(x + 1.9, 1.0, 0.2, 0, head_width=0.3, head_length=0.1,
                    fc='black', ec='black', linewidth=2)

    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2)

    plt.tight_layout()
    plt.savefig('pipeline_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ Generated: pipeline_diagram.png")

# Generate all charts
print("\n" + "="*60)
print("Generating Charts and Diagrams...")
print("="*60)
generate_reality_gap_chart()
generate_verification_summary_chart()
generate_pipeline_diagram()

# Generate presentation slides
print("\n" + "="*60)
print("Creating Presentation Slides...")
print("="*60)

slides_content = spec['slide_by_slide_content']

# Slide 1: Title
add_title_slide(slides_content[0]['content'])

# Slide 2: Section divider - Introduction
add_section_divider(2, slides_content[1]['content'])

# Slide 3: AI in Safety-Critical Systems
add_content_slide(
    3,
    slides_content[2]['title'],
    slides_content[2]['content']['bullet_points'] +
    ["\n" + slides_content[2]['content']['callout_box']['text']],
    slides_content[2]['content'].get('citations', [])
)

# Slide 4: Statement of the Problem
problem_items = (
    [slides_content[3]['content']['main_statement']] +
    slides_content[3]['content']['key_problems']
)
add_content_slide(
    4,
    slides_content[3]['title'],
    problem_items,
    slides_content[3]['content']['citations'][:4]  # First 4 citations
)

# Slide 5: Research Questions
rq_items = [
    f"{q['number']}: {q['text']}"
    for q in slides_content[4]['content']['questions']
]
add_content_slide(5, slides_content[4]['title'], rq_items)

# Slide 6: Aim and Objectives
obj_items = (
    ["AIM: " + slides_content[5]['content']['aim']['text']] +
    slides_content[5]['content']['objectives']
)
add_content_slide(6, slides_content[5]['title'], obj_items)

# Slide 7: Section divider - Literature Review
add_section_divider(7, slides_content[6]['content'])

# Slide 8: Formal Verification Landscape
lr_items = [
    "Two main approaches to neural network verification:",
    "",
    "COMPLETE METHODS (SMT Solvers):",
    "  ✅ Mathematically rigorous proofs [Katz et al., 2019]",
    "  ✅ Concrete counter-examples when violated",
    "  ❌ Exponential complexity (NP-complete)",
    "",
    "INCOMPLETE METHODS (Abstract Interpretation):",
    "  ✅ Fast (polynomial time) [Singh et al., 2018]",
    "  ✅ Scalable to larger networks",
    "  ❌ May return 'Unknown' (conservative)",
]
add_content_slide(8, slides_content[7]['title'], lr_items,
                 slides_content[7]['content']['bottom_citations'])

# Slide 9: Literature Review Summary
lr_summary_items = [
    "📚 21 peer-reviewed sources (2018-2025) analyzed",
    "",
    "Key Themes:",
    "1. Evolution: Traditional software → ML systems (stochastic, black-box)",
    "2. Techniques: Complete (SMT) vs Incomplete (Abstract Interpretation)",
    "3. Applications: Image Classification → Object Detection → Reinforcement Learning",
    "4. Tools: Marabou (SMT), ERAN (Abstract), α,β-CROWN (SOTA)",
    "5. Limitations: Reality Gap, Implementation Gap, Scalability Barrier",
    "",
    "💡 Consensus: Formal methods necessary but insufficient without addressing gaps"
]
add_content_slide(9, slides_content[8]['title'], lr_summary_items,
                 slides_content[8]['content']['citations'][:4])

# Slide 10: Research Gaps
gaps_items = [
    "Despite extensive literature, three critical gaps remain:",
    "",
    "⚠️ GAP 1: The Reality Gap",
    "  Formal proofs on abstract models ≠ safety in deployed code",
    "",
    "⚠️ GAP 2: The Implementation Gap",
    "  Verification ignores bugs in DL frameworks (PyTorch, TensorFlow)",
    "",
    "⚠️ GAP 3: Lack of Comparative Evaluation",
    "  Missing: end-to-end pipelines with quantified Violation Rates",
    "",
    "💡 THIS THESIS: PyTorch → ONNX → Marabou pipeline",
    "   Quantified 20% Reality Gap across MNIST, GTSRB, ACAS Xu"
]
add_content_slide(10, slides_content[9]['title'], gaps_items,
                 slides_content[9]['content']['citations'])

# Slide 11: Section divider - Methodology
add_section_divider(11, slides_content[10]['content'])

# Slide 12: End-to-End Pipeline (with diagram)
slide = prs.slides.add_slide(prs.slide_layouts[6])
background = slide.background
fill = background.fill
fill.solid()
fill.fore_color.rgb = RGBColor(255, 255, 255)

title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.0), Inches(0.8))
p = title_box.text_frame.paragraphs[0]
p.text = slides_content[11]['title']
p.font.size = Pt(32)
p.font.bold = True
p.font.color.rgb = COLORS['primary']

# Add pipeline diagram
if os.path.exists('pipeline_diagram.png'):
    slide.shapes.add_picture('pipeline_diagram.png',
                            Inches(1.0), Inches(2.5),
                            width=Inches(11.0))

print("✓ Slide 12: End-to-End Verification Pipeline")

# Slide 13: Datasets and Models
datasets_items = [
    "Dataset: MNIST",
    "  Purpose: Baseline (digit classification)",
    "  Input: 28×28 grayscale | 10 classes",
    "  Model: 784→256→128→64→10 (448 ReLUs)",
    "",
    "Dataset: GTSRB",
    "  Purpose: Safety-critical (traffic signs)",
    "  Input: 32×32 RGB | 43 classes",
    "  Model: 3072→512→256→128→43 (896 ReLUs)",
    "",
    "Dataset: ACAS Xu",
    "  Purpose: Aviation collision avoidance",
    "  Input: 5 sensor inputs | 5 outputs",
    "  Model: 5→50×6→5 (300 ReLUs)"
]
add_content_slide(13, slides_content[12]['title'], datasets_items)

# Slide 14: Verification Specification
spec_items = [
    "Local Robustness under L∞ Norm:",
    "",
    "  ∀x' ∈ Bε(x): f(x') = f(x)",
    "",
    "If we perturb the input by at most ε, classification must not change.",
    "",
    "Parameters:",
    "  • MNIST: ε = 0.1 (10% pixel intensity)",
    "  • GTSRB: ε = 0.02 (2% pixel intensity)",
    "  • Solver: Marabou SMT Solver",
    "  • Timeout: 300 seconds per sample"
]
add_content_slide(14, slides_content[13]['title'], spec_items)

# Slide 15: Section divider - Results
add_section_divider(15, slides_content[14]['content'])

# Slide 16: MNIST Results
results_items = [
    "Key Metrics (N=10 samples):",
    "",
    "  Standard Accuracy:      100.00% (10/10) ✅",
    "  Verified Robustness:     80.00% (8/10) 🔒",
    "  Violation Rate:          20.00% (2/10) 🔴",
    "  Robustness Drop:        −20.00% ⚠️",
    "",
    "Findings:",
    "  • 8 samples: SAFE (UNSAT) - Verified robust",
    "  • 2 samples: UNSAFE (SAT) - Counter-examples found",
    "  • Verification time: < 0.01s per sample",
    "",
    "💡 Reality Gap = 20 percentage points"
]
add_content_slide(16, slides_content[15]['title'], results_items)

# Slide 17: Quantifying Reality Gap (with chart)
slide = prs.slides.add_slide(prs.slide_layouts[6])
background = slide.background
fill = background.fill
fill.solid()
fill.fore_color.rgb = RGBColor(255, 255, 255)

title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.0), Inches(0.8))
p = title_box.text_frame.paragraphs[0]
p.text = slides_content[16]['title']
p.font.size = Pt(32)
p.font.bold = True
p.font.color.rgb = COLORS['primary']

if os.path.exists('reality_gap_chart.png'):
    slide.shapes.add_picture('reality_gap_chart.png',
                            Inches(1.5), Inches(1.5),
                            width=Inches(10.0))

# Key finding text
finding_box = slide.shapes.add_textbox(Inches(2.0), Inches(6.2), Inches(9.0), Inches(0.8))
p = finding_box.text_frame.paragraphs[0]
p.text = "📊 Reality Gap = 20 percentage points | 1 in 5 inputs has hidden vulnerabilities"
p.font.size = Pt(20)
p.font.bold = True
p.font.color.rgb = COLORS['accent']
p.alignment = PP_ALIGN.CENTER

print("✓ Slide 17: Quantifying the Reality Gap")

# Slide 18: Counter-Example Analysis
counterex_items = [
    "Marabou provided concrete adversarial examples for violated samples:",
    "",
    "🔍 OBSERVATION 1: Perturbations concentrated along vertical strokes",
    "  • Strategic placement - not random noise",
    "",
    "✅ OBSERVATION 2: Semantic meaning preserved",
    "  • Digit still looks like a '4' or '1' to humans",
    "",
    "❌ OBSERVATION 3: Brittle pixel-level features",
    "  • Model relies on local patterns, not global structure",
    "",
    "💡 Concrete counter-examples prove failures are deterministic, not random"
]
add_content_slide(18, slides_content[17]['title'], counterex_items)

# Slide 19: GTSRB Scalability
gtsrb_items = [
    "Verification on traffic sign dataset revealed computational limits:",
    "",
    "DATASET SCALE:",
    "  • Input: 32×32 RGB images (3,072 dimensions)",
    "  • Model: 512→256→128 ReLUs (896 total)",
    "  • Classes: 43 traffic signs",
    "",
    "RESULTS:",
    "  • GT-101 (Speed Limit 50): SAFE - 1,420s ✅",
    "  • GT-102 (Stop Sign): UNSAFE - 3,890s 🔴",
    "  • GT-103 (Yield): TIMEOUT - 10,800s ❓",
    "",
    "⚠️ SCALABILITY BARRIER: 3072 inputs + 896 ReLUs = exponential blowup"
]
add_content_slide(19, slides_content[18]['title'], gtsrb_items)

# Slide 20: Key Findings Summary
findings_items = [
    "FINDING 1: Reality Gap Exists and is Measurable",
    "  → 20% robustness drop demonstrates high test accuracy ≠ safety",
    "",
    "FINDING 2: Failures are Deterministic, Not Random",
    "  → SMT solver provided concrete counter-examples proving structural vulnerabilities",
    "",
    "FINDING 3: Verification is Feasible for Small Networks",
    "  → < 0.01s per sample on MNIST (448 ReLUs) enables real-time safety checks",
    "",
    "FINDING 4: Scalability Remains a Challenge",
    "  → GTSRB (896 ReLUs, 3072 inputs) faced timeouts requiring approximate methods"
]
add_content_slide(20, slides_content[19]['title'], findings_items)

# Slide 21: Section divider - Conclusion
add_section_divider(21, slides_content[20]['content'])

# Slide 22: Conclusions
conclusions_items = [
    "CONCLUSION 1: Standard Testing is Insufficient",
    "  • Test-set accuracy is necessary but NOT sufficient for safety deployment",
    "",
    "CONCLUSION 2: Formal Verification is Mandatory",
    "  • 20% violation rate proves formal methods aren't optional",
    "  • Only way to find hidden vulnerabilities before deployment",
    "",
    "CONCLUSION 3: Pipeline is Deployment-Ready",
    "  • ONNX standardization makes verification accessible",
    "  • ML engineers can verify without deep SMT knowledge"
]
add_content_slide(22, slides_content[21]['title'], conclusions_items)

# Slide 23: Contributions
contrib_items = [
    "KEY CONTRIBUTIONS TO KNOWLEDGE:",
    "",
    "📏 QUANTIFIED: Robustness Drop (20% baseline for future research)",
    "  • First empirical measurement of Reality Gap on MNIST/GTSRB",
    "",
    "🔧 DEVELOPED: Replicable PyTorch → ONNX → Marabou pipeline",
    "  • Open-source implementation available for community",
    "",
    "🖼️ PROVIDED: Visual evidence of adversarial fragility",
    "  • Counter-example figures demonstrate failure modes",
    "",
    "📊 DEMONSTRATED: Verification feasibility for safety-critical loops",
    "  • Sub-second verification enables real-time deployment"
]
add_content_slide(23, slides_content[22]['title'], contrib_items)

# Slide 24: Recommendations
rec_items = [
    "INDUSTRY & POLICY RECOMMENDATIONS:",
    "  📜 Mandate Formal Safety Certificates for high-risk AI",
    "     (automotive, healthcare, aviation)",
    "  🚫 Zero-tolerance violation rate for life-safety actuators",
    "     (e.g., emergency braking systems)",
    "  🔧 Standardize on ONNX for third-party verification audits",
    "",
    "FUTURE RESEARCH DIRECTIONS:",
    "  🔍 Develop approximate methods for deep networks",
    "     (ResNet-50, Transformers - beyond 896 ReLUs)",
    "  🎓 Integrate verification into training loop",
    "     (verified-by-design models)",
    "  🌍 Extend beyond pixel noise to geometric transformations",
    "     (rotation, lighting, atmospheric effects)"
]
add_content_slide(24, slides_content[23]['title'], rec_items)

# Slide 25: Limitations and Future Work
limitations_items = [
    "LIMITATIONS:",
    "",
    "⚠️ Small 3-layer network (448 ReLUs)",
    "  • Scalability to deep networks (ResNet, VGG) remains open question",
    "",
    "⚠️ Offline verification only",
    "  • Runtime monitoring and dynamic verification not addressed",
    "",
    "⚠️ Limited to pixel-level perturbations (L∞ norm)",
    "  • Real-world transformations (rotation, scaling) unexplored",
    "",
    "FUTURE WORK:",
    "  → Abstract interpretation for larger networks (avoid SMT explosion)",
    "  → Training-time verification (certify during gradient descent)",
    "  → Geometric invariance (rotation, scaling, atmospheric effects)"
]
add_content_slide(25, slides_content[24]['title'], limitations_items)

# Slide 26: Selected References
slide = prs.slides.add_slide(prs.slide_layouts[6])
background = slide.background
fill = background.fill
fill.solid()
fill.fore_color.rgb = RGBColor(255, 255, 255)

# Title
title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.0), Inches(0.6))
p = title_box.text_frame.paragraphs[0]
p.text = slides_content[25]['title']
p.font.size = Pt(28)
p.font.bold = True
p.font.color.rgb = COLORS['primary']

# Note
note_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(12.0), Inches(0.4))
p = note_box.text_frame.paragraphs[0]
p.text = "Key sources cited in this presentation (Full bibliography in thesis document):"
p.font.size = Pt(12)
p.font.color.rgb = COLORS['text_secondary']
p.font.italic = True

# References in 2 columns
refs = slides_content[25]['content']['references']
left_refs = refs[:2]
right_refs = refs[2:]

# Left column
left_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(6.0), Inches(5.3))
left_frame = left_box.text_frame
left_frame.word_wrap = True
idx = 0
for cat_group in left_refs:
    if idx > 0:
        left_frame.add_paragraph()
    p = left_frame.paragraphs[idx]
    p.text = f"■ {cat_group['category']}"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLORS['primary']
    idx += 1

    for item in cat_group['items'][:2]:  # First 2 items per category
        left_frame.add_paragraph()
        p = left_frame.paragraphs[idx]
        p.text = f"  {item}"
        p.font.size = Pt(9)
        p.font.color.rgb = COLORS['text_primary']
        p.level = 1
        idx += 1

# Right column
right_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.5), Inches(6.0), Inches(5.3))
right_frame = right_box.text_frame
right_frame.word_wrap = True
idx = 0
for cat_group in right_refs:
    if idx > 0:
        right_frame.add_paragraph()
    p = right_frame.paragraphs[idx]
    p.text = f"■ {cat_group['category']}"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLORS['primary']
    idx += 1

    for item in cat_group['items'][:2]:  # First 2 items per category
        right_frame.add_paragraph()
        p = right_frame.paragraphs[idx]
        p.text = f"  {item}"
        p.font.size = Pt(9)
        p.font.color.rgb = COLORS['text_primary']
        p.level = 1
        idx += 1

print("✓ Slide 26: Selected References")

# Slide 27: Thank You
slide = prs.slides.add_slide(prs.slide_layouts[6])
background = slide.background
fill = background.fill
fill.gradient()
fill.gradient_angle = 90.0
fill.gradient_stops[0].color.rgb = COLORS['primary']
fill.gradient_stops[1].color.rgb = COLORS['secondary']

# Thank you text
thanks_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(12.333), Inches(1.0))
p = thanks_box.text_frame.paragraphs[0]
p.text = "Thank You"
p.font.size = Pt(60)
p.font.bold = True
p.font.color.rgb = RGBColor(255, 255, 255)
p.alignment = PP_ALIGN.CENTER

# Questions
q_box = slide.shapes.add_textbox(Inches(0.5), Inches(3.6), Inches(12.333), Inches(0.6))
p = q_box.text_frame.paragraphs[0]
p.text = "Questions?"
p.font.size = Pt(32)
p.font.color.rgb = RGBColor(200, 220, 255)
p.alignment = PP_ALIGN.CENTER

# Contact info
contact_lines = [
    "📧 mahadi.abuhuraira@nileuniversity.edu.ng",
    "🔗 github.com/mamt4real0015/msc-thesis",
    "🎓 ResearchGate: Mahadi Abuhuraira Tukur",
    "",
    "Special thanks to Assoc. Prof. Muhammad Suleiman (Supervisor)",
    "Department of Computer Science, Nile University of Nigeria"
]

contact_box = slide.shapes.add_textbox(Inches(2.0), Inches(5.0), Inches(9.333), Inches(2.0))
contact_frame = contact_box.text_frame
for i, line in enumerate(contact_lines):
    if i > 0:
        contact_frame.add_paragraph()
    p = contact_frame.paragraphs[i]
    p.text = line
    p.font.size = Pt(14 if i < 3 else 13)
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER
    if i >= 4:
        p.font.italic = True

print("✓ Slide 27: Thank You / Closing")

# Save presentation
output_file = 'Thesis_Defense_Presentation_Mahadi_Abuhuraira.pptx'
prs.save(output_file)

print("\n" + "="*60)
print(f"✅ Presentation generated: {output_file}")
print("="*60)
print(f"Total slides created: {len(prs.slides)}")
print("Charts generated: 3")
print("="*60)
