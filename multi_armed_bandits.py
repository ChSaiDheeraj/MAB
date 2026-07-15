import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

class MultiarmedBandit(ABC):
    """Base class for Multi-Armed Bandit algorithms"""
    
    def __init__(self, num_arms, num_episodes):
        self.num_arms = num_arms
        self.num_episodes = num_episodes
        self.Q = np.zeros(num_arms)  # Action value estimates
        self.N = np.zeros(num_arms)  # Action selection counts
        self.rewards = []
        self.actions = []
        
    @abstractmethod
    def select_action(self, t):
        """Select an action based on the algorithm"""
        pass
    
    def update(self, action, reward):
        """Update the action value estimate using incremental formula"""
        self.N[action] += 1
        self.Q[action] = self.Q[action] + (1 / self.N[action]) * (reward - self.Q[action])
    
    def run_episode(self, true_rewards):
        """Run one episode of the bandit"""
        for t in range(1, self.num_episodes + 1):
            action = self.select_action(t)
            self.actions.append(action)
            
            # Get reward from environment (true reward with some noise)
            reward = true_rewards[action] + np.random.normal(0, 0.1)
            self.rewards.append(reward)
            
            # Update action value estimate
            self.update(action, reward)
    
    def get_cumulative_reward(self):
        """Calculate cumulative reward over time"""
        return np.cumsum(self.rewards)


class GreedyBandit(MultiarmedBandit):
    """Pure Greedy strategy: Always exploit"""
    
    def select_action(self, t):
        # Always choose the action with highest estimated value
        return np.argmax(self.Q)


class EpsilonGreedyBandit(MultiarmedBandit):
    """ε-Greedy strategy: Balance exploration and exploitation"""
    
    def __init__(self, num_arms, num_episodes, epsilon=0.1):
        super().__init__(num_arms, num_episodes)
        self.epsilon = epsilon
    
    def select_action(self, t):
        # With probability epsilon, explore (random action)
        if np.random.random() < self.epsilon:
            return np.random.choice(self.num_arms)
        # Otherwise, exploit (best action)
        else:
            return np.argmax(self.Q)


class UCBBandit(MultiarmedBandit):
    """Upper Confidence Bound strategy
    
    Formula: Aₜ = argmax [Qₜ(a) + c√(ln(t) / Nₜ(a))]
    where:
        - Qₜ(a): estimated reward for action a
        - Nₜ(a): number of times action a has been selected
        - t: current time step
        - c: exploration parameter
    """
    
    def __init__(self, num_arms, num_episodes, c=1.0):
        super().__init__(num_arms, num_episodes)
        self.c = c
    
    def select_action(self, t):
        # Avoid division by zero for unselected arms
        ucb_values = np.zeros(self.num_arms)
        
        for arm in range(self.num_arms):
            if self.N[arm] == 0:
                ucb_values[arm] = float('inf')  # Prioritize unselected arms
            else:
                # UCB formula: Q(a) + c * sqrt(ln(t) / N(a))
                exploitation = self.Q[arm]
                exploration = self.c * np.sqrt(np.log(t) / self.N[arm])
                ucb_values[arm] = exploitation + exploration
        
        return np.argmax(ucb_values)


class ThompsonSamplingBandit(MultiarmedBandit):
    """Thompson Sampling: Bayesian approach using Beta distributions
    
    Process:
    1. Assume each action has a Beta distribution
    2. Initial prior: Beta(1, 1) for each arm
    3. Sample from Beta(α, β) for each arm
    4. Select arm with highest sample
    5. Update based on reward:
       - If win: α += 1 → Beta(α+1, β)
       - If loss: β += 1 → Beta(α, β+1)
    """
    
    def __init__(self, num_arms, num_episodes):
        super().__init__(num_arms, num_episodes)
        # Beta distribution parameters: alpha (wins), beta (losses)
        self.alpha = np.ones(num_arms)  # Beta(1, 1) initial prior
        self.beta = np.ones(num_arms)
    
    def select_action(self, t):
        # Sample from Beta distribution for each arm
        samples = np.array([np.random.beta(self.alpha[arm], self.beta[arm]) 
                           for arm in range(self.num_arms)])
        
        # Select arm with highest sample
        return np.argmax(samples)
    
    def update(self, action, reward):
        """Update Thompson Sampling parameters"""
        super().update(action, reward)
        
        # Update Beta parameters based on reward
        if reward > 0.5:  # Treat as "win" if reward above threshold
            self.alpha[action] += 1
        else:  # Treat as "loss"
            self.beta[action] += 1


def create_bandit_environment(num_arms=5):
    """Create true reward probabilities for each arm"""
    true_rewards = np.random.uniform(0.5, 1.0, num_arms)
    return true_rewards


def run_experiment(num_arms=5, num_episodes=1000, num_runs=10):
    """Run experiment comparing different strategies"""
    
    results = {
        'Greedy': [],
        'ε-Greedy (ε=0.1)': [],
        'ε-Greedy (ε=0.5)': [],
        'UCB (c=1)': [],
        'Thompson Sampling': []
    }
    
    # Run multiple experiments
    for run in range(num_runs):
        true_rewards = create_bandit_environment(num_arms)
        
        # Greedy
        greedy = GreedyBandit(num_arms, num_episodes)
        greedy.run_episode(true_rewards)
        results['Greedy'].append(greedy.get_cumulative_reward())
        
        # ε-Greedy (ε=0.1)
        eg_01 = EpsilonGreedyBandit(num_arms, num_episodes, epsilon=0.1)
        eg_01.run_episode(true_rewards)
        results['ε-Greedy (ε=0.1)'].append(eg_01.get_cumulative_reward())
        
        # ε-Greedy (ε=0.5)
        eg_05 = EpsilonGreedyBandit(num_arms, num_episodes, epsilon=0.5)
        eg_05.run_episode(true_rewards)
        results['ε-Greedy (ε=0.5)'].append(eg_05.get_cumulative_reward())
        
        # UCB
        ucb = UCBBandit(num_arms, num_episodes, c=1.0)
        ucb.run_episode(true_rewards)
        results['UCB (c=1)'].append(ucb.get_cumulative_reward())
        
        # Thompson Sampling
        ts = ThompsonSamplingBandit(num_arms, num_episodes)
        ts.run_episode(true_rewards)
        results['Thompson Sampling'].append(ts.get_cumulative_reward())
    
    return results


def plot_results(results):
    """Plot average cumulative rewards"""
    plt.figure(figsize=(14, 7))
    
    for name, runs in results.items():
        avg_reward = np.mean(runs, axis=0)
        plt.plot(avg_reward, label=name, linewidth=2.5)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Cumulative Reward', fontsize=12)
    plt.title('Multi-Armed Bandit: Algorithm Comparison', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('bandit_comparison.png', dpi=150)
    plt.show()
    print("\n✓ Plot saved as 'bandit_comparison.png'")


def print_summary(results):
    """Print summary statistics"""
    print("\n" + "="*70)
    print("MULTI-ARMED BANDITS EXPERIMENT RESULTS")
    print("="*70)
    print(f"{'Algorithm':<25} {'Final Reward':<20} {'Std Dev':<15}")
    print("-"*70)
    
    for name, runs in results.items():
        final_rewards = [run[-1] for run in runs]
        mean_reward = np.mean(final_rewards)
        std_dev = np.std(final_rewards)
        print(f"{name:<25} {mean_reward:>15.2f}      {std_dev:>12.2f}")
    
    print("="*70)


if __name__ == "__main__":
    print("Multi-Armed Bandits Experiment")
    print("-" * 70)
    print("Comparing: Greedy, ε-Greedy, UCB, and Thompson Sampling\n")
    print("Running experiment with 5 arms and 1000 episodes (10 runs)...")
    
    results = run_experiment(num_arms=5, num_episodes=1000, num_runs=10)
    
    print_summary(results)
    
    print("\nPlotting results...")
    plot_results(results)
