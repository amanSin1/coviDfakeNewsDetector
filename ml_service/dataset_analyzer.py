# dataset_analyzer.py - Quick tool to analyze your datasets
import pandas as pd
import glob
import os

def analyze_datasets():
    """Analyze all datasets in your folder"""
    print("🔍 ANALYZING YOUR DATASETS")
    print("=" * 50)
    
    # Find all files
    patterns = ['datasets/*.csv', 'datasets/*.xlsx', 'datasets/*.tsv', '*.csv', '*.xlsx', '*.tsv']
    files = []
    for pattern in patterns:
        files.extend(glob.glob(pattern))
    
    files = list(set(files))
    
    if not files:
        print("❌ No dataset files found!")
        print("💡 Make sure your files are in:")
        print("   - datasets/ folder")
        print("   - Current directory")
        return
    
    print(f"📁 Found {len(files)} files:")
    
    for file_path in files:
        print(f"\n📄 ANALYZING: {os.path.basename(file_path)}")
        print("-" * 40)
        
        try:
            # Read file based on extension
            ext = os.path.splitext(file_path)[1].lower()
            if ext == '.csv':
                df = pd.read_csv(file_path)
            elif ext in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            elif ext == '.tsv':
                df = pd.read_csv(file_path, sep='\t')
            else:
                continue
            
            print(f"📊 Shape: {df.shape}")
            print(f"📋 Columns: {list(df.columns)}")
            
            # Look for text columns
            text_cols = []
            for col in df.columns:
                col_lower = col.lower()
                if any(term in col_lower for term in ['text', 'claim', 'title', 'content', 'news', 'article']):
                    text_cols.append(col)
            
            # Look for label columns  
            label_cols = []
            for col in df.columns:
                col_lower = col.lower()
                if any(term in col_lower for term in ['label', 'fake', 'real', 'true', 'false', 'target', 'class', 'verdict']):
                    label_cols.append(col)
                    # Show unique values
                    unique_vals = df[col].value_counts()
                    print(f"📌 {col} values: {dict(unique_vals)}")
            
            print(f"📝 Text columns: {text_cols}")
            print(f"🏷️  Label columns: {label_cols}")
            
            # Sample data
            if text_cols and len(df) > 0:
                sample_col = text_cols[0]
                print(f"📖 Sample text from '{sample_col}':")
                sample_text = str(df[sample_col].iloc[0])[:100] + "..."
                print(f"   {sample_text}")
            
            # Check if usable
            usable = len(text_cols) > 0 and len(label_cols) > 0
            print(f"✅ Usable for training: {usable}")
            
            if not usable:
                if not text_cols:
                    print("❌ Issue: No text columns found")
                    print("💡 Need columns with names like: text, claim, title, content")
                if not label_cols:
                    print("❌ Issue: No label columns found") 
                    print("💡 Need columns with names like: label, fake, real, true, false")
            
        except Exception as e:
            print(f"❌ Error reading file: {e}")
    
    print(f"\n🎯 SUMMARY")
    print("=" * 50)
    print("For the model to work, each dataset needs:")
    print("✅ A TEXT column (claim, title, content, news, etc.)")
    print("✅ A LABEL column (label, fake/real, true/false, etc.)")
    print("\nIf your files don't show as 'Usable', check the column names!")

if __name__ == "__main__":
    analyze_datasets()