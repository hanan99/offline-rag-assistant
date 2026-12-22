#!/usr/bin/env python3
"""
Clean wiki JSONL export using wiki_markup_cleaner functions
"""
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'tools'))
from wiki_markup_cleaner import clean_full_wiki_text

def clean_wiki_jsonl(input_file, output_file):
    """Read wiki JSONL, clean text field, write cleaned JSONL"""
    
    print(f"📖 Cleaning wiki data...")
    print(f"Input:  {input_file}")
    print(f"Output: {output_file}")
    
    count = 0
    skipped = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line_no, line in enumerate(infile, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                
                # Clean the text field
                if 'text' in record and record['text']:
                    record['text'] = clean_full_wiki_text(record['text'])
                
                # Write cleaned record
                outfile.write(json.dumps(record, ensure_ascii=False) + '\n')

                
                count += 1
                if count % 100 == 0:
                    print(f"  ✓ Cleaned {count} records...", end='\r')
                    
            except json.JSONDecodeError as e:
                print(f"❌ JSON error at line {line_no}: {e}")
                skipped += 1
                continue
            except Exception as e:
                print(f"❌ Error at line {line_no}: {e}")
                skipped += 1
                continue
    
    print(f"\n✅ Done! Cleaned {count} records, skipped {skipped}")
    print(f"📁 Output: {output_file}")



if __name__ == "__main__":
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(os.path.dirname(script_dir))  # Go up 2 levels to project root
    
    input_file = os.path.join("/home/hanna/company-chatbot/data/export/wiki2_api_export_2026-08-24.converted.jsonl")
    output_file = os.path.join("/home/hanna/company-chatbot/data/export/clean/wiki2_api_export_2026-08-24.converted.jsonl")
    
    clean_wiki_jsonl(input_file, output_file)
    

