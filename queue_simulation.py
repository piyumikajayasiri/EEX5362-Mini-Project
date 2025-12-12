import simpy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("opd_queue_data.csv")

# Convert arrival times to minutes
df["Arrival_Minutes"] = (
    pd.to_datetime(df["Arrival_Time"], format="%H:%M").dt.hour * 60 +
    pd.to_datetime(df["Arrival_Time"], format="%H:%M").dt.minute
)
df = df.sort_values("Arrival_Minutes")

NUM_DOCTORS = 20
SIM_TIME = 8 * 60
RANDOM_SEED = 42

waiting_times = []
service_times = []
doctor_busy_time = [0] * NUM_DOCTORS
patients_served = 0

env = simpy.Environment()
doctors = [simpy.Resource(env, capacity=1) for _ in range(NUM_DOCTORS)]

np.random.seed(RANDOM_SEED)

def patient_process(env, patient_id, doctor, arrival_time, service_time):
    """SimPy process: patient arrives, waits, receives service."""
    global patients_served

    # Arrive at the system
    yield env.timeout(arrival_time)
    arrival = env.now

    # Request doctor
    with doctor.request() as req:
        yield req
        wait = env.now - arrival
        waiting_times.append(wait)

        doctor_id = doctors.index(doctor)
        doctor_busy_time[doctor_id] += service_time

        # Service begins
        yield env.timeout(service_time)
        service_times.append(service_time)
        patients_served += 1


def setup(env, df):
    for _, row in df.iterrows():
        arrival_time = row["Arrival_Minutes"] - df["Arrival_Minutes"].min()
        service_time = row["Service_Time(min)"]

        # Random doctor assignment
        doctor_id = np.random.randint(0, NUM_DOCTORS)
        env.process(patient_process(env, row["Patient_ID"],
                                    doctors[doctor_id],
                                    arrival_time,
                                    service_time))

setup(env, df)
env.run(until=SIM_TIME)

avg_wait = np.mean(waiting_times)
avg_service = np.mean(service_times)
throughput = patients_served / (SIM_TIME / 60)
utilization = [(busy / SIM_TIME) * 100 for busy in doctor_busy_time]

print("\n--- OPD Digital Queue Simulation Results ---")
print(f"Total Patients Served: {patients_served}")
print(f"Average Waiting Time: {avg_wait:.2f} minutes")
print(f"Average Service Time: {avg_service:.2f} minutes")
print(f"Throughput: {throughput:.2f} patients/hour")

for i, u in enumerate(utilization, 1):
    print(f"Doctor {i} Utilization: {u:.2f}%")

results = {
    "Average_Waiting_Time(min)": [avg_wait],
    "Average_Service_Time(min)": [avg_service],
    "Throughput(patients_hr)": [throughput],
    **{f"Doctor_{i+1}_Utilization(%)": [u] for i, u in enumerate(utilization)}
}
pd.DataFrame(results).to_csv("simulation_results.csv", index=False)


# Histogram for Waiting Times
plt.figure(figsize=(8, 5))
plt.hist(waiting_times, bins=30)
plt.xlabel("Waiting Time (minutes)")
plt.ylabel("Frequency")
plt.title("Waiting Time Distribution")
plt.tight_layout()
plt.savefig("waiting_time_distribution.png")
plt.show()

# Doctor Utilization
plt.figure(figsize=(10, 5))
plt.bar(range(1, NUM_DOCTORS + 1), utilization)
plt.xlabel("Doctor ID")
plt.ylabel("Utilization (%)")
plt.title("Doctor Utilization Levels")
plt.tight_layout()
plt.savefig("doctor_utilization.png")
plt.show()