#!/usr/bin/env python3
"""
FRS Batch Analysis and Consent Page Detection
==============================================

This script analyzes existing FRS batch files to:
1. Identify entries with Google consent page content
2. Generate statistics on extraction success rates
3. Create a cleaned dataset excluding consent page failures
4. Prepare failed entries for re-processing
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple
import sys

class FRSBatchAnalyzer:
    def __init__(self, batch_dir: str):
        self.batch_dir = Path(batch_dir)
        self.setup_logging()
        
        # Google consent page detection patterns
        self.consent_indicators = [
            "EN English United States Deutsch English Español",
            "Before you continue to Google",
            "We use cookies and data to",
            "Accept all",
            "Reject all", 
            "More options",
            "Privacy Terms Privacy Policy",
            "Terms of Service",
            "g.co/privacytools",
            "consent.google.com",
            "Deliver and maintain Google services",
            "Track outages and protect against spam",
            "Measure audience engagement and site statistics",
            "Show personalized content, depending on your settings",
            "Non-personalized content is influenced by things like",
            "You can also visit g.co/privacytools at any time"
        ]
        
        # Statistics
        self.stats = {
            'total_batches': 0,
            'total_entries': 0,
            'total_evidence_urls': 0,
            'successful_extractions': 0,
            'consent_page_failures': 0,
            'other_failures': 0,
            'empty_content': 0,
            'good_extractions': 0
        }

    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(f'frs_batch_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log', encoding='utf-8')
            ]
        )
        self.logger = logging.getLogger(__name__)

    def is_consent_page_content(self, content: str) -> bool:
        """Detect if content is from Google consent page"""
        if not content or len(content.strip()) < 50:
            return False
        
        content_lower = content.lower()
        
        # Check for multiple consent indicators
        consent_matches = 0
        for indicator in self.consent_indicators:
            if indicator.lower() in content_lower:
                consent_matches += 1
        
        # If we find 3 or more consent indicators, it's likely a consent page
        if consent_matches >= 3:
            return True
        
        # Additional checks for specific patterns
        if ("EN English United States" in content and 
            "Accept all" in content and 
            "Reject all" in content):
            return True
        
        # Check for excessive language list (common in consent pages)
        if content.count("English") > 5 and content.count("Español") > 3:
            return True
            
        return False

    def analyze_evidence_url(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a single evidence URL extraction"""
        analysis = {
            'url': evidence.get('url', ''),
            'has_content': bool(evidence.get('full_content', '').strip()),
            'word_count': evidence.get('word_count', 0),
            'character_count': evidence.get('character_count', 0),
            'extraction_success': evidence.get('extraction_success', False),
            'extraction_method': evidence.get('extraction_method', 'unknown'),
            'is_consent_page': False,
            'status': 'unknown'
        }
        
        content = evidence.get('full_content', '')
        
        if not content.strip():
            analysis['status'] = 'empty_content'
            self.stats['empty_content'] += 1
        elif self.is_consent_page_content(content):
            analysis['is_consent_page'] = True
            analysis['status'] = 'consent_page_failure'
            self.stats['consent_page_failures'] += 1
        elif len(content.strip()) < 100:
            analysis['status'] = 'insufficient_content'
            self.stats['other_failures'] += 1
        elif analysis['extraction_success']:
            analysis['status'] = 'good_extraction'
            self.stats['good_extractions'] += 1
            self.stats['successful_extractions'] += 1
        else:
            analysis['status'] = 'extraction_failure'
            self.stats['other_failures'] += 1
        
        return analysis

    def analyze_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a single FRS entry"""
        entry_analysis = {
            'id': entry.get('id', 'unknown'),
            'total_evidence_urls': 0,
            'evidence_analyses': [],
            'good_extractions': 0,
            'consent_page_failures': 0,
            'other_failures': 0,
            'entry_success_rate': 0.0,
            'has_consent_issues': False
        }
        
        if 'evidence' in entry and isinstance(entry['evidence'], list):
            entry_analysis['total_evidence_urls'] = len(entry['evidence'])
            self.stats['total_evidence_urls'] += len(entry['evidence'])
            
            for evidence in entry['evidence']:
                if 'url' in evidence:
                    analysis = self.analyze_evidence_url(evidence)
                    entry_analysis['evidence_analyses'].append(analysis)
                    
                    if analysis['status'] == 'good_extraction':
                        entry_analysis['good_extractions'] += 1
                    elif analysis['status'] == 'consent_page_failure':
                        entry_analysis['consent_page_failures'] += 1
                        entry_analysis['has_consent_issues'] = True
                    else:
                        entry_analysis['other_failures'] += 1
        
        # Calculate success rate
        total_urls = entry_analysis['total_evidence_urls']
        if total_urls > 0:
            entry_analysis['entry_success_rate'] = entry_analysis['good_extractions'] / total_urls
        
        return entry_analysis

    def analyze_batch_file(self, batch_file: Path) -> List[Dict[str, Any]]:
        """Analyze a single batch file"""
        try:
            self.logger.info(f"📄 Analyzing batch file: {batch_file.name}")
            
            with open(batch_file, 'r', encoding='utf-8') as f:
                batch_data = json.load(f)
            
            batch_analyses = []
            for entry in batch_data:
                entry_analysis = self.analyze_entry(entry)
                batch_analyses.append(entry_analysis)
                self.stats['total_entries'] += 1
            
            return batch_analyses
            
        except Exception as e:
            self.logger.error(f"❌ Error analyzing {batch_file}: {e}")
            return []

    def find_batch_files(self, pattern: str = "frs_OXYLABS_batch_*.json") -> List[Path]:
        """Find all batch files matching the pattern"""
        batch_files = list(self.batch_dir.glob(pattern))
        batch_files.sort()
        return batch_files

    def analyze_all_batches(self) -> Dict[str, Any]:
        """Analyze all batch files"""
        self.logger.info("🔍 Starting comprehensive batch analysis...")
        
        batch_files = self.find_batch_files()
        self.stats['total_batches'] = len(batch_files)
        
        self.logger.info(f"📊 Found {len(batch_files)} batch files to analyze")
        
        all_analyses = []
        consent_page_entries = []
        good_entries = []
        failed_entries = []
        
        for batch_file in batch_files:
            batch_analyses = self.analyze_batch_file(batch_file)
            all_analyses.extend(batch_analyses)
            
            # Categorize entries
            for analysis in batch_analyses:
                if analysis['has_consent_issues']:
                    consent_page_entries.append(analysis)
                elif analysis['good_extractions'] > 0:
                    good_entries.append(analysis)
                else:
                    failed_entries.append(analysis)
        
        # Generate summary
        summary = {
            'analysis_timestamp': datetime.now().isoformat(),
            'total_statistics': self.stats.copy(),
            'success_rates': {
                'overall_success_rate': self.stats['successful_extractions'] / max(self.stats['total_evidence_urls'], 1),
                'consent_page_failure_rate': self.stats['consent_page_failures'] / max(self.stats['total_evidence_urls'], 1),
                'good_entries_rate': len(good_entries) / max(self.stats['total_entries'], 1),
                'consent_affected_entries_rate': len(consent_page_entries) / max(self.stats['total_entries'], 1)
            },
            'entry_categorization': {
                'good_entries': len(good_entries),
                'consent_page_affected': len(consent_page_entries),
                'failed_entries': len(failed_entries)
            },
            'detailed_analyses': all_analyses
        }
        
        return summary, consent_page_entries, good_entries, failed_entries

    def save_analysis_report(self, summary: Dict[str, Any], consent_entries: List[Dict[str, Any]], 
                           good_entries: List[Dict[str, Any]], failed_entries: List[Dict[str, Any]]):
        """Save detailed analysis report"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save comprehensive analysis
        analysis_file = self.batch_dir / f"frs_batch_analysis_report_{timestamp}.json"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        # Save consent page affected entries
        if consent_entries:
            consent_file = self.batch_dir / f"frs_consent_page_affected_entries_{timestamp}.json"
            with open(consent_file, 'w', encoding='utf-8') as f:
                json.dump(consent_entries, f, indent=2, ensure_ascii=False)
        
        # Save good entries summary
        if good_entries:
            good_file = self.batch_dir / f"frs_successful_entries_summary_{timestamp}.json"
            with open(good_file, 'w', encoding='utf-8') as f:
                json.dump(good_entries, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"📊 Analysis report saved: {analysis_file.name}")
        if consent_entries:
            self.logger.info(f"🚨 Consent page entries saved: {consent_file.name}")
        if good_entries:
            self.logger.info(f"✅ Good entries summary saved: {good_file.name}")

    def print_summary_statistics(self, summary: Dict[str, Any]):
        """Print comprehensive summary statistics"""
        stats = summary['total_statistics']
        rates = summary['success_rates']
        categories = summary['entry_categorization']
        
        self.logger.info("\n" + "="*80)
        self.logger.info("📊 FRS BATCH ANALYSIS SUMMARY")
        self.logger.info("="*80)
        
        self.logger.info(f"📁 Total batch files analyzed: {stats['total_batches']}")
        self.logger.info(f"📄 Total entries processed: {stats['total_entries']}")
        self.logger.info(f"🔗 Total evidence URLs: {stats['total_evidence_urls']}")
        
        self.logger.info("\n📈 EXTRACTION STATISTICS:")
        self.logger.info(f"✅ Successful extractions: {stats['successful_extractions']} ({rates['overall_success_rate']:.1%})")
        self.logger.info(f"🚨 Consent page failures: {stats['consent_page_failures']} ({rates['consent_page_failure_rate']:.1%})")
        self.logger.info(f"❌ Other failures: {stats['other_failures']}")
        self.logger.info(f"📝 Empty content: {stats['empty_content']}")
        self.logger.info(f"🎯 Good extractions: {stats['good_extractions']}")
        
        self.logger.info("\n🎯 ENTRY CATEGORIZATION:")
        self.logger.info(f"✅ Entries with good extractions: {categories['good_entries']} ({rates['good_entries_rate']:.1%})")
        self.logger.info(f"🚨 Entries affected by consent pages: {categories['consent_page_affected']} ({rates['consent_affected_entries_rate']:.1%})")
        self.logger.info(f"❌ Completely failed entries: {categories['failed_entries']}")
        
        self.logger.info("\n💡 RECOMMENDATIONS:")
        if rates['consent_page_failure_rate'] > 0.1:
            self.logger.info("🚨 HIGH consent page failure rate detected!")
            self.logger.info("   → Use the enhanced extractor with consent detection")
            self.logger.info("   → Re-process consent-affected entries")
        
        if rates['overall_success_rate'] < 0.7:
            self.logger.info("⚠️ Low overall success rate detected")
            self.logger.info("   → Consider using different extraction strategies")
            self.logger.info("   → Check for network or rate limiting issues")
        
        self.logger.info("="*80)

    def run_analysis(self):
        """Run the complete batch analysis"""
        try:
            summary, consent_entries, good_entries, failed_entries = self.analyze_all_batches()
            
            # Print summary
            self.print_summary_statistics(summary)
            
            # Save detailed reports
            self.save_analysis_report(summary, consent_entries, good_entries, failed_entries)
            
            self.logger.info("\n🎉 Batch analysis completed successfully!")
            
            return summary, consent_entries, good_entries, failed_entries
            
        except Exception as e:
            self.logger.error(f"💥 Analysis failed: {e}")
            raise

def main():
    """Main execution function"""
    batch_dir = "foreal/frs/data/processed"
    
    analyzer = FRSBatchAnalyzer(batch_dir)
    analyzer.run_analysis()

if __name__ == "__main__":
    main()