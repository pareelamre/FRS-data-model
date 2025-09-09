"""
PDF Generation Script for LLM Rationale Analysis Research Report
Converts markdown reports to professional PDF format
"""

import os
import subprocess
import sys
from datetime import datetime

def check_dependencies():
    """Check if required dependencies are available."""
    print("🔍 Checking PDF generation dependencies...")
    
    # Check for pandoc
    try:
        result = subprocess.run(['pandoc', '--version'], capture_output=True, text=True, check=True)
        print("✅ Pandoc found:", result.stdout.split('\n')[0])
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Pandoc not found")
        return False

def install_pandoc_windows():
    """Instructions for installing Pandoc on Windows."""
    print("\n📥 PANDOC INSTALLATION REQUIRED")
    print("=" * 40)
    print("To generate PDFs, you need to install Pandoc:")
    print("\nOption 1 - Using Chocolatey (if you have it):")
    print("  choco install pandoc")
    print("\nOption 2 - Direct download:")
    print("  1. Go to: https://github.com/jgm/pandoc/releases")
    print("  2. Download: pandoc-3.x.x-windows-x86_64.msi")
    print("  3. Run the installer")
    print("  4. Restart command prompt")
    print("\nOption 3 - Using pip (alternative):")
    print("  pip install pypandoc")
    print("  (This will download pandoc automatically)")

def try_pip_alternative():
    """Try to use Python libraries as alternative to pandoc."""
    print("\n🔄 Trying Python-based PDF generation...")
    
    try:
        # Try to install and use markdown-pdf alternatives
        import markdown
        import pdfkit
        print("✅ Found markdown and pdfkit libraries")
        return True
    except ImportError:
        try:
            # Try weasyprint
            import weasyprint
            import markdown
            print("✅ Found weasyprint and markdown libraries")
            return True
        except ImportError:
            try:
                # Try reportlab
                from reportlab.lib.pagesizes import letter
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
                from reportlab.lib.styles import getSampleStyleSheet
                import markdown
                print("✅ Found reportlab and markdown libraries")
                return True
            except ImportError:
                return False

def install_python_dependencies():
    """Install Python dependencies for PDF generation."""
    print("\n📦 Installing Python PDF dependencies...")
    
    packages = [
        "markdown",
        "weasyprint",
        "reportlab"
    ]
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ Installed {package}")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")

def generate_pdf_with_weasyprint(markdown_file, output_file):
    """Generate PDF using weasyprint."""
    try:
        import markdown
        import weasyprint
        
        print(f"📄 Converting {markdown_file} to PDF using WeasyPrint...")
        
        # Read markdown content
        with open(markdown_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Convert markdown to HTML
        md = markdown.Markdown(extensions=['tables', 'toc'])
        html_content = md.convert(md_content)
        
        # Add CSS styling for professional look
        css_style = """
        <style>
        body { 
            font-family: 'Times New Roman', serif; 
            font-size: 12pt; 
            line-height: 1.6; 
            margin: 1in; 
            color: #333;
        }
        h1 { 
            color: #2c3e50; 
            border-bottom: 2px solid #3498db; 
            padding-bottom: 10px;
            font-size: 24pt;
        }
        h2 { 
            color: #34495e; 
            margin-top: 30px;
            font-size: 18pt;
        }
        h3 { 
            color: #7f8c8d; 
            font-size: 14pt;
        }
        table { 
            border-collapse: collapse; 
            width: 100%; 
            margin: 20px 0;
        }
        th, td { 
            border: 1px solid #bdc3c7; 
            padding: 8px; 
            text-align: left;
        }
        th { 
            background-color: #ecf0f1; 
            font-weight: bold;
        }
        blockquote { 
            border-left: 4px solid #3498db; 
            margin: 20px 0; 
            padding-left: 20px;
            font-style: italic;
        }
        code { 
            background-color: #f8f9fa; 
            padding: 2px 4px; 
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }
        .page-break { page-break-before: always; }
        @page { 
            @top-center {
                content: "LLM Rationale Analysis Research Report";
                font-size: 10pt;
                color: #7f8c8d;
            }
            @bottom-center {
                content: counter(page);
                font-size: 10pt;
                color: #7f8c8d;
            }
        }
        </style>
        """
        
        # Combine CSS and HTML
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>LLM Rationale Analysis Research Report</title>
            {css_style}
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        # Generate PDF
        html_doc = weasyprint.HTML(string=full_html)
        html_doc.write_pdf(output_file)
        
        print(f"✅ PDF generated successfully: {output_file}")
        return True
        
    except Exception as e:
        print(f"❌ WeasyPrint failed: {e}")
        return False

def generate_pdf_with_pandoc(markdown_file, output_file):
    """Generate PDF using pandoc."""
    try:
        print(f"📄 Converting {markdown_file} to PDF using Pandoc...")
        
        # Pandoc command with professional styling
        cmd = [
            'pandoc',
            markdown_file,
            '-o', output_file,
            '--pdf-engine=wkhtmltopdf',  # or 'xelatex'
            '--variable', 'geometry:margin=1in',
            '--variable', 'fontsize=12pt',
            '--variable', 'mainfont=Times New Roman',
            '--table-of-contents',
            '--highlight-style=github'
        ]
        
        subprocess.run(cmd, check=True)
        print(f"✅ PDF generated successfully: {output_file}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Pandoc failed: {e}")
        # Try simpler pandoc command
        try:
            simple_cmd = ['pandoc', markdown_file, '-o', output_file]
            subprocess.run(simple_cmd, check=True)
            print(f"✅ PDF generated with basic formatting: {output_file}")
            return True
        except subprocess.CalledProcessError:
            return False
    except FileNotFoundError:
        print("❌ Pandoc not found in PATH")
        return False

def generate_simple_html_pdf(markdown_file, output_file):
    """Generate a simple HTML version that can be printed to PDF."""
    try:
        import markdown
        
        print(f"📄 Creating printable HTML version of {markdown_file}...")
        
        # Read markdown content
        with open(markdown_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Convert markdown to HTML
        md = markdown.Markdown(extensions=['tables', 'toc'])
        html_content = md.convert(md_content)
        
        # Create professional HTML
        html_file = output_file.replace('.pdf', '.html')
        
        html_template = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>LLM Rationale Analysis Research Report</title>
            <style>
                body {{ 
                    font-family: 'Times New Roman', serif; 
                    font-size: 12pt; 
                    line-height: 1.6; 
                    max-width: 8.5in; 
                    margin: 0 auto; 
                    padding: 1in;
                    color: #333;
                }}
                h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #34495e; margin-top: 30px; }}
                h3 {{ color: #7f8c8d; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #bdc3c7; padding: 8px; text-align: left; }}
                th {{ background-color: #ecf0f1; font-weight: bold; }}
                code {{ background-color: #f8f9fa; padding: 2px 4px; border-radius: 3px; }}
                @media print {{
                    body {{ margin: 0.5in; }}
                    .no-print {{ display: none; }}
                }}
            </style>
        </head>
        <body>
            <div class="no-print" style="background: #e8f4fd; padding: 15px; margin-bottom: 20px; border-radius: 5px;">
                <h3>📄 Printable Research Report</h3>
                <p><strong>Instructions:</strong> Press Ctrl+P (Cmd+P on Mac) to print this page to PDF.</p>
                <p><strong>Settings:</strong> Use "More settings" → Paper size: A4 → Margins: Default</p>
            </div>
            {html_content}
        </body>
        </html>
        """
        
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_template)
        
        print(f"✅ HTML version created: {html_file}")
        print("📌 To convert to PDF:")
        print("   1. Open the HTML file in your browser")
        print("   2. Press Ctrl+P (or Cmd+P)")
        print("   3. Choose 'Save as PDF' as destination")
        print("   4. Adjust settings if needed and save")
        
        return True
        
    except Exception as e:
        print(f"❌ HTML generation failed: {e}")
        return False

def main():
    """Main PDF generation function."""
    print("📄 LLM RATIONALE ANALYSIS REPORT - PDF GENERATION")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Define file paths
    reports = [
        {
            'input': 'Research_Grade_LLM_Rationale_Analysis_Report.md',
            'output': 'Research_Grade_LLM_Rationale_Analysis_Report.pdf',
            'title': 'Main Research Report'
        },
        {
            'input': 'Executive_Summary_LLM_Research.md',
            'output': 'Executive_Summary_LLM_Research.pdf',
            'title': 'Executive Summary'
        }
    ]
    
    # Check which files exist
    available_reports = []
    for report in reports:
        if os.path.exists(report['input']):
            available_reports.append(report)
            print(f"✅ Found: {report['title']} ({report['input']})")
        else:
            print(f"❌ Missing: {report['title']} ({report['input']})")
    
    if not available_reports:
        print("❌ No report files found to convert!")
        return
    
    # Try different PDF generation methods
    success = False
    
    # Method 1: Try Pandoc
    if check_dependencies():
        print("\n🔄 Attempting PDF generation with Pandoc...")
        for report in available_reports:
            if generate_pdf_with_pandoc(report['input'], report['output']):
                success = True
    else:
        install_pandoc_windows()
    
    # Method 2: Try Python libraries
    if not success:
        print("\n🔄 Attempting PDF generation with Python libraries...")
        
        # Try to install dependencies
        install_python_dependencies()
        
        for report in available_reports:
            if generate_pdf_with_weasyprint(report['input'], report['output']):
                success = True
    
    # Method 3: Generate HTML for manual conversion
    if not success:
        print("\n🔄 Generating printable HTML versions...")
        for report in available_reports:
            generate_simple_html_pdf(report['input'], report['output'])
        success = True
    
    if success:
        print(f"\n✅ PDF GENERATION COMPLETED")
        print("📁 Generated files:")
        for report in available_reports:
            pdf_path = report['output']
            html_path = report['output'].replace('.pdf', '.html')
            
            if os.path.exists(pdf_path):
                print(f"   📄 {pdf_path} (PDF)")
            if os.path.exists(html_path):
                print(f"   🌐 {html_path} (Printable HTML)")
    else:
        print(f"\n❌ PDF generation failed. Please try manual conversion:")
        print("   1. Open the markdown files in VS Code")
        print("   2. Install 'Markdown PDF' extension")
        print("   3. Right-click → 'Markdown PDF: Export (pdf)'")

if __name__ == "__main__":
    main()
