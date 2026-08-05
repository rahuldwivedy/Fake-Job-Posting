"""
Fake Job Posting Detection - Exploratory Data Analysis
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

df = pd.read_csv('/home/claude/project/data/fake_job_postings.csv')

report = {}
report['shape'] = df.shape
report['class_balance'] = df['fraudulent'].value_counts().to_dict()
report['class_balance_pct'] = (df['fraudulent'].value_counts(normalize=True) * 100).round(2).to_dict()

# Missing values
missing = df.isnull().sum().sort_values(ascending=False)
missing_pct = (missing / len(df) * 100).round(1)
report['missing_pct'] = missing_pct[missing_pct > 0].to_dict()

# Text length features
for col in ['description', 'company_profile', 'requirements', 'benefits']:
    df[col] = df[col].fillna('')
    df[f'{col}_len'] = df[col].str.len()

report['avg_desc_len_real'] = float(df[df.fraudulent==0]['description_len'].mean())
report['avg_desc_len_fake'] = float(df[df.fraudulent==1]['description_len'].mean())
report['avg_profile_len_real'] = float(df[df.fraudulent==0]['company_profile_len'].mean())
report['avg_profile_len_fake'] = float(df[df.fraudulent==1]['company_profile_len'].mean())

# Missing company_profile / logo association with fraud
df['has_profile'] = (df['company_profile'].str.strip() != '').astype(int)
report['fraud_rate_no_profile'] = float(df[df['has_profile']==0]['fraudulent'].mean()*100)
report['fraud_rate_with_profile'] = float(df[df['has_profile']==1]['fraudulent'].mean()*100)

report['fraud_rate_no_logo'] = float(df[df['has_company_logo']==0]['fraudulent'].mean()*100)
report['fraud_rate_with_logo'] = float(df[df['has_company_logo']==1]['fraudulent'].mean()*100)

report['fraud_rate_no_questions'] = float(df[df['has_questions']==0]['fraudulent'].mean()*100)
report['fraud_rate_with_questions'] = float(df[df['has_questions']==1]['fraudulent'].mean()*100)

report['fraud_rate_telecommute'] = float(df[df['telecommuting']==1]['fraudulent'].mean()*100)
report['fraud_rate_no_telecommute'] = float(df[df['telecommuting']==0]['fraudulent'].mean()*100)

# Employment type fraud rates
et = df.groupby('employment_type')['fraudulent'].agg(['mean','count'])
et['mean'] = (et['mean']*100).round(2)
report['employment_type_fraud_rate'] = et.to_dict()

# Top fraudulent industries (min 20 postings)
ind = df.groupby('industry')['fraudulent'].agg(['mean','count'])
ind = ind[ind['count']>=20].sort_values('mean', ascending=False).head(10)
ind['mean'] = (ind['mean']*100).round(2)
report['top_fraud_industries'] = ind.to_dict()

# Top fraudulent job titles (min 10 postings)
tit = df.groupby('title')['fraudulent'].agg(['mean','count'])
tit = tit[tit['count']>=10].sort_values('mean', ascending=False).head(10)
tit['mean'] = (tit['mean']*100).round(2)
report['top_fraud_titles'] = tit.to_dict()

with open('/home/claude/project/outputs/eda_report.json', 'w') as f:
    json.dump(report, f, indent=2, default=str)

# ---- Plots ----
# 1. Class balance
fig, ax = plt.subplots(figsize=(6,4.5))
counts = df['fraudulent'].value_counts().sort_index()
colors = ['#4C9AFF', '#FF5C5C']
bars = ax.bar(['Genuine', 'Fraudulent'], counts.values, color=colors)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x()+b.get_width()/2, v+150, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontweight='bold')
ax.set_title('Class Distribution: Genuine vs Fraudulent Job Postings', fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Postings')
plt.tight_layout()
plt.savefig('/home/claude/project/plots/class_balance.png', bbox_inches='tight')
plt.close()

# 2. Missing values
fig, ax = plt.subplots(figsize=(7,5))
top_missing = missing_pct[missing_pct>0].sort_values()
ax.barh(top_missing.index, top_missing.values, color='#4C9AFF')
ax.set_xlabel('% Missing')
ax.set_title('Missing Values by Column', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/project/plots/missing_values.png', bbox_inches='tight')
plt.close()

# 3. Fraud rate by key binary flags
fig, ax = plt.subplots(figsize=(7,4.5))
flags = ['Company Logo', 'Screening Questions', 'Company Profile', 'Telecommuting']
with_flag = [report['fraud_rate_with_logo'], report['fraud_rate_with_questions'], report['fraud_rate_with_profile'], report['fraud_rate_telecommute']]
without_flag = [report['fraud_rate_no_logo'], report['fraud_rate_no_questions'], report['fraud_rate_no_profile'], report['fraud_rate_no_telecommute']]
x = np.arange(len(flags))
w = 0.35
ax.bar(x-w/2, without_flag, w, label='Absent', color='#FF5C5C')
ax.bar(x+w/2, with_flag, w, label='Present', color='#4C9AFF')
ax.set_xticks(x); ax.set_xticklabels(flags, rotation=15)
ax.set_ylabel('Fraud Rate (%)')
ax.set_title('Fraud Rate by Posting Attribute', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/project/plots/fraud_rate_by_flag.png', bbox_inches='tight')
plt.close()

# 4. Text length comparison
fig, ax = plt.subplots(figsize=(7,4.5))
data_to_plot = [df[df.fraudulent==0]['description_len'].clip(upper=3000),
                df[df.fraudulent==1]['description_len'].clip(upper=3000)]
bp = ax.boxplot(data_to_plot, labels=['Genuine','Fraudulent'], patch_artist=True, showfliers=False)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
ax.set_ylabel('Description Length (chars)')
ax.set_title('Job Description Length: Genuine vs Fraudulent', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/project/plots/desc_length.png', bbox_inches='tight')
plt.close()

print("EDA complete. Report saved to outputs/eda_report.json")
print(json.dumps(report, indent=2, default=str)[:3000])
