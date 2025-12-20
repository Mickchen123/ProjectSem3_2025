import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
colors = ['#2E86AB', '#A23B72']  

sprint1_hours = [0, 4, 8, 12, 16]
sprint1_ideal = [24, 18, 12, 6, 0]
sprint1_actual = [24, 20, 14, 6, 0]

fig1, ax1 = plt.subplots(figsize=(10, 6), dpi=300)

ax1.plot(sprint1_hours, sprint1_ideal, color=colors[0], linewidth=2.5, label='Ideal Burndown', linestyle='--')
ax1.plot(sprint1_hours, sprint1_actual, color=colors[1], linewidth=2.5, label='Actual Burndown', marker='o', markersize=6)

ax1.set_title('Sprint 1 Burndown Chart', fontsize=14, fontweight='bold', pad=20)
ax1.set_xlabel('Working Hours', fontsize=12)
ax1.set_ylabel('Remaining Story Points', fontsize=12)
ax1.set_xticks(sprint1_hours)
ax1.set_yticks(np.arange(0, 25, 4))
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=10)

plt.tight_layout()
plt.savefig('sprint1_burndown.png', bbox_inches='tight')
plt.close(fig1)  
print("Sprint 1 saved as：sprint1_burndown.png")

sprint2_days = [0, 1, 2, 3, 4, 5, 6, 8]
sprint2_ideal = [50, 40, 30, 20, 10, 0, 0, 0]
sprint2_actual = [50, 45, 35, 28, 18, 12, 6, 0]

fig2, ax2 = plt.subplots(figsize=(10, 6), dpi=300)

ax2.plot(sprint2_days, sprint2_ideal, color=colors[0], linewidth=2.5, label='Ideal Burndown', linestyle='--')

ax2.set_title('Sprint 2 Burndown Chart', fontsize=14, fontweight='bold', pad=20)
ax2.set_xlabel('Working Days', fontsize=12)
ax2.set_ylabel('Remaining Story Points', fontsize=12)
ax2.set_xticks(sprint2_days)
ax2.set_yticks(np.arange(0, 51, 10))
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=10)

plt.tight_layout()
plt.savefig('sprint2_burndown.png', bbox_inches='tight')
plt.close(fig2)
print("Sprint 2 saved as：sprint2_burndown.png")