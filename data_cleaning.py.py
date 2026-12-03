import re
import pandas as pd

# 1. Load the raw file
df = pd.read_csv("glassdoor_jobs_raw_synthetic.csv")

# 2. Remove duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

# 3. Salary: flags first, then drop rows with no salary (-1)
sal = df["Salary Estimate"].astype(str)
df["hourly"] = sal.str.lower().str.contains("per hour").astype(int)
df["employer_provided"] = sal.str.lower().str.contains("employer").astype(int)
df = df[df["Salary Estimate"].astype(str) != "-1"].copy()

# 4. Parse min / max / avg salary (in $K per year)
nums = df["Salary Estimate"].apply(lambda x: re.findall(r"\d+", x))
df["min_salary"] = nums.apply(lambda x: int(x[0]))
df["max_salary"] = nums.apply(lambda x: int(x[1]))
# convert hourly pay to annual $K (2080 working hours per year)
for col in ["min_salary", "max_salary"]:
    df[col] = df.apply(lambda r: int(r[col] * 2080 / 1000) if r["hourly"] else r[col], axis=1)
df["avg_salary"] = (df["min_salary"] + df["max_salary"]) / 2

# 5. Company name: remove the rating glued after the newline
df["company_txt"] = df["Company Name"].apply(lambda x: x.split("\n")[0])

# 6. States
df["job_state"] = df["Location"].apply(lambda x: "Remote" if x == "Remote" else x.split(",")[-1].strip())
df["hq_state"] = df["Headquarters"].apply(lambda x: x.split(",")[-1].strip())
df["same_state"] = (df["job_state"] == df["hq_state"]).astype(int)

# 7. Company age (-1 stays -1 when Founded is missing)
df["age"] = df["Founded"].apply(lambda x: x if x < 1 else 2026 - x)

# 8. Skill flags from the job description
desc = df["Job Description"].str.lower()
skills = {"python_yn": r"python", "R_yn": r"\br\b", "spark": r"spark", "aws": r"aws",
          "excel": r"excel", "sql_yn": r"sql", "tensorflow_yn": r"tensorflow", "tableau_yn": r"tableau"}
for col, pat in skills.items():
    df[col] = desc.apply(lambda x: int(bool(re.search(pat, x))))

# 9. Simplify job title and seniority
def simplify(t):
    t = t.lower()
    if "data scientist" in t or "data science" in t: return "data scientist"
    if "data engineer" in t: return "data engineer"
    if "analyst" in t: return "analyst"
    if "machine learning" in t: return "mle"
    if "manager" in t: return "manager"
    if "director" in t: return "director"
    return "na"

def seniority(t):
    t = t.lower()
    if any(w in t for w in ["sr", "senior", "lead", "principal"]): return "senior"
    if any(w in t for w in ["jr", "junior"]): return "jr"
    return "na"

df["job_simp"] = df["Job Title"].apply(simplify)
df["seniority"] = df["Job Title"].apply(seniority)

# 10. Text length, competitor count, tidy size
df["desc_len"] = df["Job Description"].apply(len)
df["num_comp"] = df["Competitors"].apply(lambda x: 0 if x == "-1" else len(x.split(",")))
df["Size"] = df["Size"].str.replace(" employees", "")

# 11. Drop columns that are now redundant, save
df = df.drop(columns=["Salary Estimate", "Company Name", "Competitors"]).reset_index(drop=True)
df.to_csv("glassdoor_jobs_cleaned_synthetic.csv", index=False)
print(df.shape)
