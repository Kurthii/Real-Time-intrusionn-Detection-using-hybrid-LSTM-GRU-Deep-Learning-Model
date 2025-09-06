import pandas as pd

# Path to your ARFF file
arff_path = r"C:\Users\kurju\Downloads\KDDTest+.arff\KDDTest+.arff"
csv_path = r"C:\Users\kurju\Downloads\KDDTest+.csv"

# Read the ARFF file manually: skip header lines until @data
with open(arff_path, 'r') as f:
    lines = f.readlines()

# Find the line where @data starts
for i, line in enumerate(lines):
    if line.strip().lower() == "@data":
        data_start = i + 1
        break

# Read the data portion into a DataFrame
data_lines = lines[data_start:]
df = pd.DataFrame([x.strip().split(',') for x in data_lines])

# Optional: assign column names manually (from ARFF header)
# Example for NSL-KDD (replace with full 42-column list if needed)
columns = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes',
    'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
    'num_compromised','root_shell','su_attempted','num_root','num_file_creations',
    'num_shells','num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate','srv_serror_rate',
    'rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate',
    'dst_host_count','dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate','label'
]
df.columns = columns

# Save to CSV
df.to_csv(csv_path, index=False)
print(f"✅ CSV saved: {csv_path}")

