from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
import matplotlib.pyplot as plt
import numpy as np
import os

# Function to create a confusion matrix visualization
def create_confusion_matrix_plot(confusion_matrix, labels, output_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    cax = ax.matshow(confusion_matrix, cmap='Blues')
    plt.colorbar(cax)

    # Set axis labels
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    
    # Rotate the x-axis labels
    plt.xticks(rotation=45, ha="right")

    # Annotate each cell with the numeric value
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{confusion_matrix[i, j]}", ha="center", va="center", color="black")

    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

# Function to generate the DOCX report
def generate_report(accuracy, confusion_matrix, labels, output_path):
    doc = Document()

    # Title Page
    doc.add_heading('Research Grade Accuracy Analysis Report', level=1).alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    doc.add_paragraph('Author: Your Name').alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    doc.add_paragraph('Institution: Technical University').alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    doc.add_paragraph('Date: September 10, 2025').alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    doc.add_page_break()

    # Abstract
    doc.add_heading('Abstract', level=1)
    doc.add_paragraph(
        "This report presents the accuracy analysis of the DeepSeek-R1 model's predictions. The analysis includes a confusion matrix, "
        "accuracy score, and visualizations to provide insights into the model's performance."
    )
    doc.add_page_break()

    # Introduction
    doc.add_heading('Introduction', level=1)
    doc.add_paragraph(
        "The DeepSeek-R1 model is designed to predict outcomes based on input data. This report evaluates the model's performance "
        "using accuracy as the primary metric."
    )

    # Methodology
    doc.add_heading('Methodology', level=1)
    doc.add_paragraph(
        "The accuracy was calculated by comparing the model's predictions with the ground truth. A confusion matrix was generated "
        "to visualize the distribution of predictions."
    )

    # Results
    doc.add_heading('Results', level=1)
    doc.add_paragraph(f"Overall Accuracy: {accuracy:.2f}%")

    # Add confusion matrix image
    confusion_matrix_path = os.path.join(os.path.dirname(output_path), 'confusion_matrix.png')
    create_confusion_matrix_plot(confusion_matrix, labels, confusion_matrix_path)
    doc.add_picture(confusion_matrix_path, width=Inches(4), height=Inches(4))
    doc.add_paragraph("Figure 1: Confusion Matrix")

    # Discussion
    doc.add_heading('Discussion', level=1)
    doc.add_paragraph(
        "The confusion matrix highlights the model's strengths and weaknesses. The high accuracy score indicates that the model "
        "performs well overall."
    )

    # Conclusion
    doc.add_heading('Conclusion', level=1)
    doc.add_paragraph(
        "The DeepSeek-R1 model achieved an accuracy of 94.66%, demonstrating its effectiveness. Future work could focus on "
        "improving predictions for specific classes."
    )

    # Save the document
    doc.save(output_path)

# Example usage
if __name__ == "__main__":
    # Example data
    accuracy = 94.66
    confusion_matrix = np.array([[50, 2, 1], [3, 45, 2], [1, 2, 48]])
    labels = ['Class A', 'Class B', 'Class C']

    # Output path
    output_docx_path = "accuracy_analysis_report.docx"

    # Generate the report
    generate_report(accuracy, confusion_matrix, labels, output_docx_path)
    print(f"Report generated: {output_docx_path}")
