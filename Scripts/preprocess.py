"""
ACL-OCL Data Preprocessing Pipeline
Strategy: Select top 5000 papers with available JSON files by citations
No venue restrictions
"""

import os
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Set
import re
from tqdm import tqdm
import pickle


class Config:
    """Configuration parameters"""
    BASE_DIR = Path(r"E:\Github\DSA4213\Final_Project")
    JSON_DIR = BASE_DIR / "Original_Data" / "Full_text_JSON"
    PARQUET_PATH = BASE_DIR / "Original_Data" / "acl-publication-info.74k.v2.parquet"
    OUTPUT_DIR = BASE_DIR / "Data"
    
    TOP_N_PAPERS = 5000
    MIN_YEAR = 2010
    MAX_YEAR = 2024
    
    MIN_PARAGRAPH_LENGTH = 50
    MAX_PARAGRAPH_LENGTH = 2000
    
    SAMPLE_SIZE = None


class PaperFilter:
    """Paper quality filter"""
    
    def __init__(self, config: Config, available_acl_ids: Set[str]):
        self.config = config
        self.metadata_df = None
        self.available_acl_ids = available_acl_ids
        
    def load_metadata(self):
        """Load parquet metadata"""
        print("Loading metadata...")
        self.metadata_df = pd.read_parquet(self.config.PARQUET_PATH)
        print(f"Loaded {len(self.metadata_df)} papers")
        return self
    
    def filter_papers(self) -> pd.DataFrame:
        """Apply quality filtering - select top N with available JSON files"""
        print("\nApplying quality filters...")
        df = self.metadata_df.copy()
        
        initial_count = len(df)
        print(f"Initial papers: {initial_count}")
        
        # Filter 1: Must have JSON file available
        df = df[df['acl_id'].isin(self.available_acl_ids)]
        print(f"Has JSON file: {len(df)}")
        
        # Filter 2: Must have abstract or full_text
        df = df[(df['abstract'].notna()) | (df['full_text'].notna())]
        print(f"Has text content: {len(df)}")
        
        # Filter 3: Year range
        df['year_int'] = pd.to_numeric(df['year'], errors='coerce')
        df = df[(df['year_int'] >= self.config.MIN_YEAR) & 
                (df['year_int'] <= self.config.MAX_YEAR)]
        print(f"Year {self.config.MIN_YEAR}-{self.config.MAX_YEAR}: {len(df)}")
        
        # Sort by citation count and select top N
        df = df.sort_values('numcitedby', ascending=False)
        
        # Take top N, but no more than available
        n_to_select = min(self.config.TOP_N_PAPERS, len(df))
        df = df.head(n_to_select)
        
        print(f"\nFiltering complete: Selected top {len(df)} papers by citations")
        print(f"Citation range: {df['numcitedby'].min():.0f} - {df['numcitedby'].max():.0f}")
        print(f"Mean citations: {df['numcitedby'].mean():.0f}")
        print(f"Median citations: {df['numcitedby'].median():.0f}")
        
        return df


class TextExtractor:
    """Extract structured text from JSON files"""
    
    def __init__(self, config: Config):
        self.config = config
        self.file_cache = {}
        self._build_file_cache()
        
    def _build_file_cache(self):
        """Build a cache mapping acl_id to file path for fast lookup"""
        print("Building file location cache...")
        json_dir = self.config.JSON_DIR
        
        for prefix_dir in json_dir.iterdir():
            if not prefix_dir.is_dir() or not prefix_dir.name.startswith('prefix'):
                continue
            
            json_subdir = prefix_dir / 'json'
            if not json_subdir.exists():
                continue
            
            for venue_dir in json_subdir.iterdir():
                if not venue_dir.is_dir():
                    continue
                
                for json_file in venue_dir.glob('*.json'):
                    acl_id = json_file.stem
                    self.file_cache[acl_id] = json_file
        
        print(f"Cached {len(self.file_cache)} JSON files")
        
    def get_available_acl_ids(self) -> Set[str]:
        """Return set of all available acl_ids"""
        return set(self.file_cache.keys())
    
    def find_json_file(self, acl_id: str) -> Optional[Path]:
        """Find JSON file corresponding to acl_id using cache"""
        if pd.isna(acl_id):
            return None
        
        return self.file_cache.get(acl_id, None)
    
    def extract_paragraphs_from_body(self, body_text: List[Dict]) -> List[Dict]:
        """Extract paragraphs from body_text"""
        paragraphs = []
        
        for item in body_text:
            text = item.get('text', '').strip()
            section = item.get('section', 'unknown')
            
            if len(text) < self.config.MIN_PARAGRAPH_LENGTH:
                continue
            
            if len(text) > self.config.MAX_PARAGRAPH_LENGTH:
                sentences = re.split(r'(?<=[.!?])\s+', text)
                current_para = ""
                
                for sent in sentences:
                    if len(current_para) + len(sent) <= self.config.MAX_PARAGRAPH_LENGTH:
                        current_para += sent + " "
                    else:
                        if current_para:
                            paragraphs.append({
                                'text': current_para.strip(),
                                'section': section
                            })
                        current_para = sent + " "
                
                if current_para:
                    paragraphs.append({
                        'text': current_para.strip(),
                        'section': section
                    })
            else:
                paragraphs.append({
                    'text': text,
                    'section': section
                })
        
        return paragraphs
    
    def extract_from_json(self, json_path: Path) -> Optional[Dict]:
        """Extract all required information from JSON file"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            paper_data = {
                'paper_id': data.get('paper_id', ''),
                'title': data.get('title', ''),
                'abstract': data.get('abstract', ''),
                'authors': data.get('authors', []),
                'year': data.get('year', ''),
            }
            
            pdf_parse = data.get('pdf_parse', {})
            body_text = pdf_parse.get('body_text', [])
            
            paragraphs = self.extract_paragraphs_from_body(body_text)
            paper_data['paragraphs'] = paragraphs
            
            return paper_data
            
        except Exception as e:
            return None


class CorpusBuilder:
    """Build final retrieval corpus"""
    
    def __init__(self, config: Config):
        self.config = config
        self.corpus = []
        
    def build_corpus(self, filtered_df: pd.DataFrame, extractor: TextExtractor):
        """Build corpus from filtered papers"""
        print("\nBuilding retrieval corpus...")
        
        if self.config.SAMPLE_SIZE:
            filtered_df = filtered_df.sample(n=min(self.config.SAMPLE_SIZE, len(filtered_df)))
            print(f"Sample mode: processing {len(filtered_df)} papers")
        
        success_count = 0
        fail_count = 0
        total_passages = 0
        
        for idx, row in tqdm(filtered_df.iterrows(), total=len(filtered_df), desc="Processing papers"):
            acl_id = row['acl_id']
            
            json_path = extractor.find_json_file(acl_id)
            
            if json_path is None:
                fail_count += 1
                continue
            
            paper_data = extractor.extract_from_json(json_path)
            
            if paper_data is None:
                fail_count += 1
                continue
            
            if paper_data['title'] and paper_data['abstract']:
                self.corpus.append({
                    'passage_id': f"{acl_id}_abstract",
                    'paper_id': acl_id,
                    'title': paper_data['title'],
                    'section': 'abstract',
                    'text': f"{paper_data['title']}\n\n{paper_data['abstract']}",
                    'metadata': {
                        'year': row['year'],
                        'venue': row.get('booktitle', ''),
                        'citations': int(row['numcitedby']),
                        'authors': paper_data.get('authors', [])
                    }
                })
                total_passages += 1
            
            for para_idx, para in enumerate(paper_data['paragraphs']):
                self.corpus.append({
                    'passage_id': f"{acl_id}_para{para_idx}",
                    'paper_id': acl_id,
                    'title': paper_data['title'],
                    'section': para['section'],
                    'text': para['text'],
                    'metadata': {
                        'year': row['year'],
                        'venue': row.get('booktitle', ''),
                        'citations': int(row['numcitedby']),
                        'authors': paper_data.get('authors', [])
                    }
                })
                total_passages += 1
            
            success_count += 1
        
        print(f"\nCorpus building complete")
        print(f"  Successfully processed: {success_count} papers")
        print(f"  Failed: {fail_count} papers")
        print(f"  Generated passages: {total_passages}")
        
        return self.corpus
    
    def save_corpus(self):
        """Save corpus to disk"""
        print("\nSaving corpus...")
        
        if len(self.corpus) == 0:
            print("WARNING: Corpus is empty. No files will be saved.")
            return {
                'total_papers': 0,
                'total_passages': 0,
                'sections': {},
                'avg_passage_length': 0
            }
        
        self.config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        json_path = self.config.OUTPUT_DIR / "corpus.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.corpus, f, ensure_ascii=False, indent=2)
        print(f"JSON saved to: {json_path}")
        
        pkl_path = self.config.OUTPUT_DIR / "corpus.pkl"
        with open(pkl_path, 'wb') as f:
            pickle.dump(self.corpus, f)
        print(f"Pickle saved to: {pkl_path}")
        
        stats = {
            'total_papers': len(set([p['paper_id'] for p in self.corpus])),
            'total_passages': len(self.corpus),
            'sections': {},
            'avg_passage_length': sum([len(p['text']) for p in self.corpus]) / len(self.corpus)
        }
        
        for passage in self.corpus:
            section = passage['section']
            stats['sections'][section] = stats['sections'].get(section, 0) + 1
        
        stats_path = self.config.OUTPUT_DIR / "corpus_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        print(f"Statistics saved to: {stats_path}")
        
        return stats


def main():
    """Main pipeline"""
    print("-" * 80)
    print("ACL-OCL Data Preprocessing Pipeline")
    print("Strategy: Select top 5000 papers with available JSON by citations")
    print("No venue restrictions")
    print("-" * 80)
    
    config = Config()
    
    # Step 1: Build file cache and get available acl_ids
    extractor = TextExtractor(config)
    available_acl_ids = extractor.get_available_acl_ids()
    print(f"Found {len(available_acl_ids)} papers with JSON files")
    
    # Step 2: Filter papers (only among those with JSON files)
    paper_filter = PaperFilter(config, available_acl_ids)
    paper_filter.load_metadata()
    filtered_df = paper_filter.filter_papers()
    
    if len(filtered_df) == 0:
        print("\nERROR: No papers remaining after filtering.")
        return
    
    # Step 3: Build corpus
    builder = CorpusBuilder(config)
    corpus = builder.build_corpus(filtered_df, extractor)
    
    # Step 4: Save results
    stats = builder.save_corpus()
    
    # Step 5: Print statistics
    print("\n" + "-" * 80)
    print("Final Statistics")
    print("-" * 80)
    print(f"Total papers: {stats['total_papers']}")
    print(f"Total passages: {stats['total_passages']}")
    if stats['total_passages'] > 0:
        print(f"Average passage length: {stats['avg_passage_length']:.0f} characters")
        print(f"\nTop 10 section distribution:")
        for section, count in sorted(stats['sections'].items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {section}: {count}")
    
    print("\nPreprocessing complete")
    print("-" * 80)
    
    if len(corpus) > 0:
        print("\nSample passages:")
        for i in range(min(3, len(corpus))):
            passage = corpus[i]
            print(f"\n{'-' * 80}")
            print(f"ID: {passage['passage_id']}")
            print(f"Paper: {passage['title']}")
            print(f"Section: {passage['section']}")
            print(f"Citations: {passage['metadata']['citations']}")
            print(f"Text preview: {passage['text'][:200]}...")


if __name__ == "__main__":
    main()
