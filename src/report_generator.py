from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Preformatted, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
import os

def add_border(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.black)
    canvas.setLineWidth(3)
    canvas.rect(0.5*inch, 0.5*inch, letter[0]-1.0*inch, letter[1]-1.0*inch)
    canvas.restoreState()

def get_file_content(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {e}"

def generate_report(output_filename="Final_Project_Report.pdf"):
    doc = SimpleDocTemplate(output_filename, pagesize=letter,
                            rightMargin=72, leftMargin=72,
                            topMargin=72, bottomMargin=72)
    
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Justify', alignment=TA_JUSTIFY, spaceAfter=12, fontSize=11, leading=14))
    styles.add(ParagraphStyle(name='CenterTitle', alignment=TA_CENTER, fontSize=24, spaceAfter=20, fontName='Helvetica-Bold'))
    styles.add(ParagraphStyle(name='CenterSubtitle', alignment=TA_CENTER, fontSize=16, spaceAfter=12, fontName='Helvetica'))
    styles.add(ParagraphStyle(name='CodeHeader', fontSize=12, fontName='Helvetica-Bold', spaceAfter=6, spaceBefore=12))
    
    # Custom Code Style (simulating Preformatted but with smaller font)
    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Code'],
        fontSize=8,
        leading=10,
        fontName='Courier',
        alignment=TA_LEFT,
        leftIndent=20,
        rightIndent=20,
        spaceAfter=10,
        backColor=colors.whitesmoke,
        borderColor=colors.lightgrey,
        borderWidth=0.5,
        borderPadding=5
    )

    story = []
    
    # --- Title Page ---
    story.append(Spacer(1, 2.5*inch))
    story.append(Paragraph("Automated Email Classification System", styles['CenterTitle']))
    story.append(Paragraph("Using GenAI-Enhanced Models", styles['CenterSubtitle']))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph("Final Project Report", styles['CenterSubtitle']))
    story.append(PageBreak())

    # --- 1. Introduction ---
    story.append(Paragraph("1. Introduction", styles['Heading1']))
    intro_text = """
    In the modern digital era, enterprise communication is overwhelmed by the sheer volume of emails. 
    Manual categorization of these emails is not only labor-intensive but also prone to human error. 
    This project presents a robust, AI-powered Automated Email Classification System designed to 
    streamline this process by automatically categorizing emails into <b>Spam, Promotions, Support, and Personal</b>.
    """
    story.append(Paragraph(intro_text, styles['Justify']))
    
    # --- 2. Methodology ---
    story.append(Paragraph("2. Methodology", styles['Heading1']))
    
    story.append(Paragraph("2.1 Data Generation", styles['Heading2']))
    story.append(Paragraph("""
    To ensure a robust training process, a high-volume synthetic dataset (26,000+ records) was generated 
    using the <b>Faker</b> library. This allowed us to simulate diverse intent patterns and inject realistic noise 
    (typos, variable lengths) to test model robustness.
    """, styles['Justify']))

    story.append(Paragraph("2.2 Feature Engineering & Classification", styles['Heading2']))
    story.append(Paragraph("""
    We implemented a hybrid approach supporting both <b>TF-IDF</b> for efficient keyword-based classification 
    and <b>Transformer Embeddings (BERT)</b> for semantic understanding. The final deployed model uses a 
    <b>Multinomial Naive Bayes</b> classifier which offered the best balance of speed and accuracy (F1-score > 0.98).
    """, styles['Justify']))

    # --- 3. Results ---
    story.append(Paragraph("3. Results", styles['Heading1']))
    story.append(Paragraph("""
    The system demonstrated exceptional performance. The Confusion Matrix below shows the model's 
    ability to correctly predict labels on the test set.
    """, styles['Justify']))
    
    cm_path = "confusion_matrix.png"
    if os.path.exists(cm_path):
        story.append(Spacer(1, 0.1*inch))
        im = Image(cm_path, width=4.5*inch, height=3.5*inch)
        im.hAlign = 'CENTER'
        story.append(im)
        story.append(Spacer(1, 0.1*inch))
    
    story.append(PageBreak())

    # --- 4. Project Structure ---
    story.append(Paragraph("4. Project Structure", styles['Heading1']))
    structure_text = """
├── main.py                 # Training pipeline entry point
├── predict.py              # Real-time inference script
├── requirements.txt        # Dependencies
├── README.md               # Documentation
├── data/
│   └── dataset.csv         # Generated dataset
├── models/
│   ├── model_nb.joblib     # Trained Classifier
│   └── vectorizer.joblib   # TF-IDF Vectorizer
└── src/
    ├── classifier.py       # Model wrapper
    ├── data_generator.py   # Synthetic data engine
    ├── data_loader.py      # Data ingestion utility
    ├── evaluator.py        # Metrics & Visualization
    └── vectorizer.py       # Feature extraction logic
    """
    story.append(Preformatted(structure_text, code_style))
    story.append(PageBreak())

    # --- 5. Source Code Appendices ---
    story.append(Paragraph("5. Source Code", styles['Heading1']))

    files_to_include = [
        ("src/data_generator.py", "Data Generation Script"),
        ("main.py", "Main Training Pipeline"),
        ("predict.py", "Prediction Script"),
        ("src/classifier.py", "Classifier Wrapper"),
        ("src/vectorizer.py", "Vectorizer Logic"),
    ]

    for filepath, title in files_to_include:
        # Check if file exists
        if not os.path.exists(filepath):
            continue

        # Create the header for the file
        header = Paragraph(f"File: {filepath} ({title})", styles['Heading2'])
        
        # Get content
        content = get_file_content(filepath)
        # simplistic formatting: replace tabs with spaces
        content = content.replace('\t', '    ')
        
        code_block = Preformatted(content, code_style)

        # Logic: Always start new file on new page to keep it clean and ensure title is with code
        story.append(PageBreak()) 
        story.append(KeepTogether([header, Spacer(1, 10), code_block]))

    doc.build(story, onFirstPage=add_border, onLaterPages=add_border)
    print(f"Report generated: {output_filename}")

if __name__ == "__main__":
    generate_report()
