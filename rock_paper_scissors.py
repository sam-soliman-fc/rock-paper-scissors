#!/usr/bin/env python3
"""
🎮 Rock, Paper, Scissors - Ultimate Edition
============================================
Features:
- Best of X rounds mode
- ML-powered AI using Q-Learning (Reinforcement Learning)
- Leaderboard with persistent scores
- Statistics tracking (win rate, streaks, move analysis)
- Extended mode: Rock, Paper, Scissors, Lizard, Spock
- Persistent ML model that improves across sessions

Author: Built with GitHub Copilot
"""

import random
import json
import os
import pickle
from collections import Counter, deque
from datetime import datetime
from typing import Optional, Tuple, List

# Try to import numpy, fall back to pure Python if not available
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("⚠️  NumPy not found. Install with: pip install numpy")
    print("   Running with pure Python fallback (slightly slower).\n")

# =============================================================================
# CONSTANTS
# =============================================================================

CLASSIC_MOVES = ["rock", "paper", "scissors"]
EXTENDED_MOVES = ["rock", "paper", "scissors", "lizard", "spock"]

# What each move beats (classic mode)
CLASSIC_WINS = {
    "rock": ["scissors"],
    "paper": ["rock"],
    "scissors": ["paper"]
}

# What each move beats (extended mode - Rock, Paper, Scissors, Lizard, Spock)
EXTENDED_WINS = {
    "rock": ["scissors", "lizard"],
    "paper": ["rock", "spock"],
    "scissors": ["paper", "lizard"],
    "lizard": ["paper", "spock"],
    "spock": ["rock", "scissors"]
}

# Fun descriptions for extended mode wins
EXTENDED_DESCRIPTIONS = {
    ("scissors", "paper"): "Scissors cuts Paper",
    ("paper", "rock"): "Paper covers Rock",
    ("rock", "lizard"): "Rock crushes Lizard",
    ("lizard", "spock"): "Lizard poisons Spock",
    ("spock", "scissors"): "Spock smashes Scissors",
    ("scissors", "lizard"): "Scissors decapitates Lizard",
    ("lizard", "paper"): "Lizard eats Paper",
    ("paper", "spock"): "Paper disproves Spock",
    ("spock", "rock"): "Spock vaporizes Rock",
    ("rock", "scissors"): "Rock crushes Scissors"
}

LEADERBOARD_FILE = os.path.join(os.path.dirname(__file__), "leaderboard.json")
ML_MODEL_FILE = os.path.join(os.path.dirname(__file__), "ml_model.pkl")

# =============================================================================
# Q-LEARNING ML AGENT (Reinforcement Learning)
# =============================================================================

class QLearningAgent:
    """
    A Reinforcement Learning agent using Q-Learning.
    
    This is REAL Machine Learning:
    - Learns optimal policy through trial and error
    - Updates Q-values based on rewards (wins/losses)
    - Uses epsilon-greedy exploration
    - State = last N player moves (encoded)
    - Action = AI's move choice
    - Persists learning across sessions
    
    Q-Learning Formula:
    Q(s,a) = Q(s,a) + α * (reward + γ * max(Q(s',a')) - Q(s,a))
    """
    
    def __init__(self, extended_mode: bool = False, load_model: bool = True):
        self.extended_mode = extended_mode
        self.moves = EXTENDED_MOVES if extended_mode else CLASSIC_MOVES
        self.wins_map = EXTENDED_WINS if extended_mode else CLASSIC_WINS
        self.n_actions = len(self.moves)
        
        # Q-Learning hyperparameters
        self.alpha = 0.3          # Learning rate
        self.gamma = 0.9          # Discount factor
        self.epsilon = 0.2        # Exploration rate (20% random exploration)
        self.epsilon_decay = 0.995  # Decay exploration over time
        self.min_epsilon = 0.05   # Minimum exploration
        
        # State representation: last 3 player moves
        self.state_history_length = 3
        self.player_history: deque = deque(maxlen=self.state_history_length)
        
        # Q-table: maps state -> action values
        # State is a tuple of last N moves (encoded as indices)
        self.q_table: dict = {}
        
        # Track last state-action for learning
        self.last_state: Optional[Tuple] = None
        self.last_action: Optional[int] = None
        
        # Training statistics
        self.total_games = 0
        self.total_wins = 0
        
        # Load existing model if available
        if load_model:
            self._load_model()
    
    def _encode_state(self) -> Tuple:
        """Encode current player history as a state tuple."""
        if len(self.player_history) < self.state_history_length:
            # Pad with -1 for unknown moves
            padding = [-1] * (self.state_history_length - len(self.player_history))
            moves = [self.moves.index(m) for m in self.player_history]
            return tuple(padding + moves)
        return tuple(self.moves.index(m) for m in self.player_history)
    
    def _get_q_values(self, state: Tuple) -> List[float]:
        """Get Q-values for a state, initializing if needed."""
        if state not in self.q_table:
            # Initialize with small random values to break ties
            if HAS_NUMPY:
                self.q_table[state] = np.random.uniform(0, 0.1, self.n_actions).tolist()
            else:
                self.q_table[state] = [random.uniform(0, 0.1) for _ in range(self.n_actions)]
        return self.q_table[state]
    
    def _argmax(self, values: List[float]) -> int:
        """Return index of maximum value (pure Python fallback for np.argmax)."""
        if HAS_NUMPY:
            return int(np.argmax(values))
        return max(range(len(values)), key=lambda i: values[i])
    
    def choose_move(self) -> str:
        """
        Choose a move using epsilon-greedy policy.
        
        - With probability epsilon: explore (random move)
        - With probability 1-epsilon: exploit (best Q-value move)
        """
        state = self._encode_state()
        self.last_state = state
        
        # Epsilon-greedy action selection
        if random.random() < self.epsilon:
            # Explore: random action
            action = random.randint(0, self.n_actions - 1)
        else:
            # Exploit: best action based on Q-values
            q_values = self._get_q_values(state)
            action = self._argmax(q_values)
        
        self.last_action = action
        return self.moves[action]
    
    def record_player_move(self, move: str):
        """Record player's move to update state."""
        self.player_history.append(move)
    
    def learn(self, reward: float):
        """
        Update Q-values based on the reward received.
        
        Rewards:
        - Win: +1.0
        - Tie: +0.1
        - Loss: -1.0
        """
        if self.last_state is None or self.last_action is None:
            return
        
        # Get current Q-value
        q_values = self._get_q_values(self.last_state)
        current_q = q_values[self.last_action]
        
        # Get next state's max Q-value
        next_state = self._encode_state()
        next_q_values = self._get_q_values(next_state)
        max_next_q = max(next_q_values)  # Pure Python max works on lists
        
        # Q-Learning update
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[self.last_state][self.last_action] = new_q
        
        # Decay epsilon (explore less over time)
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        
        # Track stats
        self.total_games += 1
        if reward > 0:
            self.total_wins += 1
    
    def _save_model(self):
        """Save the Q-table to disk for persistence."""
        model_data = {
            'q_table': self.q_table,
            'epsilon': self.epsilon,
            'total_games': self.total_games,
            'total_wins': self.total_wins,
            'extended_mode': self.extended_mode
        }
        try:
            with open(ML_MODEL_FILE, 'wb') as f:
                pickle.dump(model_data, f)
        except IOError:
            pass  # Silently fail if can't save
    
    def _load_model(self):
        """Load Q-table from disk if available."""
        if os.path.exists(ML_MODEL_FILE):
            try:
                with open(ML_MODEL_FILE, 'rb') as f:
                    data = pickle.load(f)
                    # Only load if same game mode
                    if data.get('extended_mode') == self.extended_mode:
                        self.q_table = data.get('q_table', {})
                        self.epsilon = data.get('epsilon', 0.2)
                        self.total_games = data.get('total_games', 0)
                        self.total_wins = data.get('total_wins', 0)
            except (IOError, pickle.PickleError):
                pass  # Start fresh if can't load
    
    def get_stats(self) -> dict:
        """Get ML agent statistics."""
        win_rate = (self.total_wins / self.total_games * 100) if self.total_games > 0 else 0
        return {
            'total_games': self.total_games,
            'total_wins': self.total_wins,
            'win_rate': win_rate,
            'epsilon': self.epsilon,
            'q_table_size': len(self.q_table),
            'is_trained': self.total_games >= 50
        }
    
    def reset_episode(self):
        """Reset for a new game (but keep learned Q-values)."""
        self.player_history.clear()
        self.last_state = None
        self.last_action = None
        self._save_model()  # Save after each game


# =============================================================================
# LEGACY PATTERN-BASED AI (kept for comparison/fallback)
# =============================================================================

class SmartAI:
    """
    Heuristic AI that uses pattern matching (NOT Machine Learning).
    Kept for comparison with the ML agent.
    """
    
    def __init__(self, extended_mode: bool = False):
        self.player_history: list[str] = []
        self.pattern_length = 3  # Look for patterns of this length
        self.extended_mode = extended_mode
        self.wins_map = EXTENDED_WINS if extended_mode else CLASSIC_WINS
        self.moves = EXTENDED_MOVES if extended_mode else CLASSIC_MOVES
        
    def record_player_move(self, move: str):
        """Record the player's move for pattern analysis."""
        self.player_history.append(move)
        
    def get_counter_move(self, predicted_move: str) -> str:
        """Return a move that beats the predicted move."""
        for move, beats in self.wins_map.items():
            if predicted_move in beats:
                return move
        return random.choice(self.moves)
    
    def predict_player_move(self) -> Optional[str]:
        """
        Predict the player's next move based on patterns and frequency.
        Returns None if not enough data.
        """
        if len(self.player_history) < 3:
            return None
            
        # Strategy 1: Look for repeating patterns
        if len(self.player_history) >= self.pattern_length * 2:
            recent_pattern = tuple(self.player_history[-self.pattern_length:])
            
            # Search for this pattern earlier in history
            for i in range(len(self.player_history) - self.pattern_length * 2 + 1):
                if tuple(self.player_history[i:i+self.pattern_length]) == recent_pattern:
                    # Found pattern! Predict the move that followed
                    next_idx = i + self.pattern_length
                    if next_idx < len(self.player_history):
                        return self.player_history[next_idx]
        
        # Strategy 2: Frequency analysis - predict most common move
        move_counts = Counter(self.player_history[-10:])  # Last 10 moves
        most_common = move_counts.most_common(1)[0][0]
        
        # Add some randomness to avoid being too predictable
        if random.random() < 0.7:  # 70% use prediction
            return most_common
            
        return None
    
    def choose_move(self) -> str:
        """
        Choose a move using smart strategy or random if not enough data.
        """
        prediction = self.predict_player_move()
        
        if prediction:
            # Counter the predicted move
            return self.get_counter_move(prediction)
        else:
            # Random choice when not enough data
            return random.choice(self.moves)
    
    def reset(self):
        """Reset the AI's learning for a new game."""
        self.player_history.clear()


# =============================================================================
# GAME STATISTICS
# =============================================================================

class GameStats:
    """Track comprehensive game statistics."""
    
    def __init__(self):
        self.total_rounds = 0
        self.wins = 0
        self.losses = 0
        self.ties = 0
        self.current_streak = 0
        self.best_win_streak = 0
        self.best_loss_streak = 0
        self.move_history: list[str] = []
        self.result_history: list[str] = []  # 'win', 'loss', 'tie'
        
    def record_round(self, player_move: str, result: str):
        """Record the result of a round."""
        self.total_rounds += 1
        self.move_history.append(player_move)
        self.result_history.append(result)
        
        if result == "win":
            self.wins += 1
            if self.current_streak >= 0:
                self.current_streak += 1
            else:
                self.current_streak = 1
            self.best_win_streak = max(self.best_win_streak, self.current_streak)
        elif result == "loss":
            self.losses += 1
            if self.current_streak <= 0:
                self.current_streak -= 1
            else:
                self.current_streak = -1
            self.best_loss_streak = max(self.best_loss_streak, abs(self.current_streak))
        else:
            self.ties += 1
            # Ties don't break streaks
            
    @property
    def win_rate(self) -> float:
        """Calculate win rate (excluding ties)."""
        games = self.wins + self.losses
        return (self.wins / games * 100) if games > 0 else 0.0
    
    def get_move_distribution(self) -> dict:
        """Get distribution of moves used."""
        if not self.move_history:
            return {}
        counts = Counter(self.move_history)
        total = len(self.move_history)
        return {move: f"{count} ({count/total*100:.1f}%)" 
                for move, count in counts.most_common()}
    
    def display(self):
        """Display comprehensive statistics."""
        print("\n" + "=" * 50)
        print("📊 GAME STATISTICS")
        print("=" * 50)
        print(f"  Total Rounds: {self.total_rounds}")
        print(f"  Wins: {self.wins} | Losses: {self.losses} | Ties: {self.ties}")
        print(f"  Win Rate: {self.win_rate:.1f}%")
        print(f"  Best Win Streak: {self.best_win_streak}")
        print(f"  Best Loss Streak: {self.best_loss_streak}")
        
        if self.current_streak > 0:
            print(f"  Current Streak: 🔥 {self.current_streak} wins!")
        elif self.current_streak < 0:
            print(f"  Current Streak: ❄️ {abs(self.current_streak)} losses")
        else:
            print("  Current Streak: Even")
            
        move_dist = self.get_move_distribution()
        if move_dist:
            print("\n  Your Move Distribution:")
            for move, stat in move_dist.items():
                emoji = {"rock": "🪨", "paper": "📄", "scissors": "✂️", 
                        "lizard": "🦎", "spock": "🖖"}.get(move, "")
                print(f"    {emoji} {move.capitalize()}: {stat}")
        print("=" * 50)


# =============================================================================
# LEADERBOARD
# =============================================================================

class Leaderboard:
    """Persistent leaderboard system."""
    
    def __init__(self):
        self.entries = self._load()
        
    def _load(self) -> list:
        """Load leaderboard from file."""
        if os.path.exists(LEADERBOARD_FILE):
            try:
                with open(LEADERBOARD_FILE, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return []
        return []
    
    def _save(self):
        """Save leaderboard to file."""
        with open(LEADERBOARD_FILE, 'w') as f:
            json.dump(self.entries, f, indent=2)
            
    def add_entry(self, player_name: str, wins: int, losses: int, 
                  mode: str, rounds_to_win: int):
        """Add a new leaderboard entry."""
        entry = {
            "player": player_name,
            "wins": wins,
            "losses": losses,
            "mode": mode,
            "rounds_to_win": rounds_to_win,
            "win_rate": wins / (wins + losses) * 100 if (wins + losses) > 0 else 0,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "score": self._calculate_score(wins, losses, rounds_to_win)
        }
        self.entries.append(entry)
        self.entries.sort(key=lambda x: x["score"], reverse=True)
        self.entries = self.entries[:20]  # Keep top 20
        self._save()
        
        # Return rank
        for i, e in enumerate(self.entries):
            if e == entry:
                return i + 1
        return len(self.entries)
    
    def _calculate_score(self, wins: int, losses: int, rounds_to_win: int) -> int:
        """Calculate a score for ranking (higher is better)."""
        # Base score from win ratio
        if losses == 0:
            ratio_score = wins * 100
        else:
            ratio_score = int((wins / losses) * 50)
        
        # Bonus for higher difficulty (more rounds)
        difficulty_bonus = rounds_to_win * 10
        
        # Bonus for winning more games
        win_bonus = wins * 5
        
        return ratio_score + difficulty_bonus + win_bonus
    
    def display(self, top_n: int = 10):
        """Display the leaderboard."""
        print("\n" + "=" * 60)
        print("🏆 LEADERBOARD - TOP PLAYERS")
        print("=" * 60)
        
        if not self.entries:
            print("  No entries yet! Be the first to play!")
            print("=" * 60)
            return
            
        print(f"{'Rank':<6}{'Player':<15}{'W-L':<10}{'Rate':<10}{'Mode':<12}{'Date':<12}")
        print("-" * 60)
        
        for i, entry in enumerate(self.entries[:top_n], 1):
            rank_emoji = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, f" {i}")
            wl = f"{entry['wins']}-{entry['losses']}"
            rate = f"{entry['win_rate']:.0f}%"
            mode = f"Bo{entry['rounds_to_win']}"
            if entry.get('mode') == 'extended':
                mode += "+"
            date = entry['date'].split()[0]
            
            print(f"{rank_emoji:<6}{entry['player']:<15}{wl:<10}{rate:<10}{mode:<12}{date:<12}")
        
        print("=" * 60)


# =============================================================================
# MAIN GAME CLASS
# =============================================================================

class RockPaperScissors:
    """Main game controller."""
    
    def __init__(self):
        self.extended_mode = False
        self.rounds_to_win = 3
        self.player_name = "Player"
        self.use_ml = True  # Default to ML agent
        self.ai = None  # Will be initialized in setup
        self.stats = GameStats()
        self.leaderboard = Leaderboard()
        self.player_score = 0
        self.ai_score = 0
        
    @property
    def moves(self) -> list:
        return EXTENDED_MOVES if self.extended_mode else CLASSIC_MOVES
    
    @property
    def wins_map(self) -> dict:
        return EXTENDED_WINS if self.extended_mode else CLASSIC_WINS
    
    def clear_screen(self):
        """Clear the terminal screen."""
        os.system('cls' if os.name == 'nt' else 'clear')
        
    def print_banner(self):
        """Print the game banner."""
        self.clear_screen()
        banner = """
╔═══════════════════════════════════════════════════════════════╗
║     🎮 ROCK, PAPER, SCISSORS - ULTIMATE EDITION 🎮            ║
║                                                               ║
║         🪨  Rock  |  📄  Paper  |  ✂️  Scissors               ║
"""
        if self.extended_mode:
            banner += """║              🦎  Lizard  |  🖖  Spock                        ║
"""
        banner += """╚═══════════════════════════════════════════════════════════════╝
"""
        print(banner)
        
    def get_input(self, prompt: str, valid_options: list = None) -> str:
        """Get validated user input."""
        while True:
            user_input = input(prompt).strip().lower()
            
            if valid_options is None:
                return user_input
                
            if user_input in valid_options:
                return user_input
                
            # Check for shortcuts
            shortcuts = {opt[0]: opt for opt in valid_options}
            if user_input in shortcuts:
                return shortcuts[user_input]
                
            print(f"❌ Invalid option! Please choose from: {', '.join(valid_options)}")
            
    def setup_game(self):
        """Set up game options."""
        self.print_banner()
        
        # Get player name
        print("👤 Enter your name (or press Enter for 'Player'): ", end="")
        name = input().strip()
        self.player_name = name if name else "Player"
        
        # Choose game mode
        print(f"\nWelcome, {self.player_name}! 🎉\n")
        print("Choose game mode:")
        print("  [1] Classic (Rock, Paper, Scissors)")
        print("  [2] Extended (Rock, Paper, Scissors, Lizard, Spock)")
        mode = self.get_input("\nYour choice (1/2): ", ["1", "2"])
        self.extended_mode = (mode == "2")
        
        # Choose AI type
        print("\nChoose your opponent:")
        print("  [1] 🧠 ML Agent (Q-Learning - Real Machine Learning!)")
        print("      └─ Learns through rewards, improves across sessions")
        print("  [2] 📊 Pattern AI (Heuristic - Statistical Analysis)")
        print("      └─ Uses pattern matching and frequency analysis")
        ai_choice = self.get_input("\nYour choice (1/2): ", ["1", "2"])
        self.use_ml = (ai_choice == "1")
        
        if self.use_ml:
            self.ai = QLearningAgent(extended_mode=self.extended_mode)
            ml_stats = self.ai.get_stats()
            if ml_stats['total_games'] > 0:
                print(f"\n   🤖 ML Agent loaded! (Trained on {ml_stats['total_games']} games)")
                print(f"      Win rate: {ml_stats['win_rate']:.1f}%")
            else:
                print("\n   🤖 Fresh ML Agent! It will learn as you play.")
        else:
            self.ai = SmartAI(extended_mode=self.extended_mode)
            print("\n   📊 Pattern AI selected!")
        
        # Choose rounds to win
        print("\nHow many wins needed to take the match?")
        print("  [1] First to 1 (Quick game)")
        print("  [3] First to 3 (Standard)")
        print("  [5] First to 5 (Extended)")
        print("  [7] First to 7 (Marathon)")
        rounds = self.get_input("\nYour choice (1/3/5/7): ", ["1", "3", "5", "7"])
        self.rounds_to_win = int(rounds)
        
        print(f"\n✅ Game set! First to {self.rounds_to_win} wins!")
        if self.use_ml:
            print("   ML Agent will learn from wins/losses using Q-Learning! 🧠")
        else:
            print("   Pattern AI will analyze your move patterns! 📊")
        input("\nPress Enter to start...")
        
    def determine_winner(self, player_move: str, ai_move: str) -> str:
        """Determine the winner of a round. Returns 'win', 'loss', or 'tie'."""
        if player_move == ai_move:
            return "tie"
        elif ai_move in self.wins_map[player_move]:
            return "win"
        else:
            return "loss"
            
    def get_win_description(self, winner_move: str, loser_move: str) -> str:
        """Get a fun description of how the winning move beat the losing move."""
        if self.extended_mode and (winner_move, loser_move) in EXTENDED_DESCRIPTIONS:
            return EXTENDED_DESCRIPTIONS[(winner_move, loser_move)]
        
        descriptions = {
            ("rock", "scissors"): "Rock crushes Scissors! 💥",
            ("scissors", "paper"): "Scissors cuts Paper! ✂️",
            ("paper", "rock"): "Paper covers Rock! 📄"
        }
        return descriptions.get((winner_move, loser_move), f"{winner_move} beats {loser_move}!")
        
    def play_round(self) -> bool:
        """Play a single round. Returns True if game should continue."""
        self.print_banner()
        
        # Show score and AI type
        ai_type = "🧠 ML" if self.use_ml else "📊 Pattern"
        print(f"📊 Score: {self.player_name} {self.player_score} - {self.ai_score} AI ({ai_type})")
        print(f"   First to {self.rounds_to_win} wins!\n")
        
        # Show move options
        move_emojis = {"rock": "🪨", "paper": "📄", "scissors": "✂️", 
                       "lizard": "🦎", "spock": "🖖"}
        print("Choose your move:")
        for move in self.moves:
            print(f"  [{move[0].upper()}] {move_emojis[move]} {move.capitalize()}")
        print("  [Q] Quit game")
        
        # Get player move
        valid = self.moves + ["q", "quit"]
        player_move = self.get_input("\nYour move: ", valid)
        
        if player_move in ["q", "quit"]:
            return False
            
        # AI chooses
        ai_move = self.ai.choose_move()
        self.ai.record_player_move(player_move)
        
        # Show moves
        print(f"\n{'─' * 40}")
        print(f"  {self.player_name}: {move_emojis[player_move]} {player_move.upper()}")
        print(f"  AI: {move_emojis[ai_move]} {ai_move.upper()}")
        print(f"{'─' * 40}")
        
        # Determine winner
        result = self.determine_winner(player_move, ai_move)
        self.stats.record_round(player_move, result)
        
        # ML Agent learns from the result (reward signal)
        if self.use_ml and hasattr(self.ai, 'learn'):
            if result == "win":
                self.ai.learn(-1.0)  # AI lost = negative reward for AI
            elif result == "loss":
                self.ai.learn(1.0)   # AI won = positive reward for AI
            else:
                self.ai.learn(0.1)   # Tie = small positive reward
        
        if result == "win":
            self.player_score += 1
            print(f"\n🎉 YOU WIN! {self.get_win_description(player_move, ai_move)}")
        elif result == "loss":
            self.ai_score += 1
            print(f"\n😔 AI wins! {self.get_win_description(ai_move, player_move)}")
        else:
            print("\n🤝 It's a TIE!")
            
        # Check for match winner
        if self.player_score >= self.rounds_to_win:
            print(f"\n🏆 CONGRATULATIONS {self.player_name.upper()}! YOU WON THE MATCH! 🏆")
            return False
        elif self.ai_score >= self.rounds_to_win:
            print(f"\n🤖 AI WINS THE MATCH! Better luck next time!")
            return False
            
        input("\nPress Enter to continue...")
        return True
        
    def end_game(self):
        """Handle end of game - show stats and update leaderboard."""
        self.print_banner()
        
        # Show final score
        ai_type = "ML Agent" if self.use_ml else "Pattern AI"
        print(f"\n🎮 FINAL SCORE: {self.player_name} {self.player_score} - {self.ai_score} {ai_type}")
        
        if self.player_score > self.ai_score:
            print(f"\n🎊 {self.player_name} is the CHAMPION! 🎊")
        elif self.ai_score > self.player_score:
            print("\n🤖 AI claims victory this time!")
        else:
            print("\n🤝 It's a draw!")
            
        # Show statistics
        self.stats.display()
        
        # Show ML Agent stats if using ML
        if self.use_ml and hasattr(self.ai, 'get_stats'):
            ml_stats = self.ai.get_stats()
            print("\n" + "=" * 50)
            print("🧠 ML AGENT STATISTICS")
            print("=" * 50)
            print(f"  Total games trained: {ml_stats['total_games']}")
            print(f"  AI win rate: {ml_stats['win_rate']:.1f}%")
            print(f"  Exploration rate (ε): {ml_stats['epsilon']:.2f}")
            print(f"  Q-table states learned: {ml_stats['q_table_size']}")
            if ml_stats['is_trained']:
                print("  Status: 🎓 Well-trained!")
            else:
                print(f"  Status: 📚 Learning... ({50 - ml_stats['total_games']} more games to train)")
            print("=" * 50)
            
            # Save the model
            self.ai.reset_episode()
        
        # Update leaderboard (only if player won at least one round)
        if self.player_score > 0:
            mode = "extended" if self.extended_mode else "classic"
            rank = self.leaderboard.add_entry(
                self.player_name,
                self.player_score,
                self.ai_score,
                mode,
                self.rounds_to_win
            )
            print(f"\n📝 Your score has been saved! Rank: #{rank}")
            
    def show_main_menu(self) -> str:
        """Show main menu and get choice."""
        self.print_banner()
        print("MAIN MENU")
        print("─" * 30)
        print("  [1] 🎮 Play Game")
        print("  [2] 🏆 View Leaderboard")
        print("  [3] 📖 How to Play")
        print("  [4] 🚪 Exit")
        print("─" * 30)
        
        return self.get_input("\nYour choice: ", ["1", "2", "3", "4"])
        
    def show_instructions(self):
        """Show how to play."""
        self.clear_screen()
        print("""
╔═══════════════════════════════════════════════════════════════╗
║                     📖 HOW TO PLAY                            ║
╚═══════════════════════════════════════════════════════════════╝

CLASSIC MODE:
  🪨  Rock crushes ✂️  Scissors
  ✂️  Scissors cuts 📄  Paper
  📄  Paper covers 🪨  Rock

EXTENDED MODE (Lizard, Spock):
  All classic rules PLUS:
  🪨  Rock crushes 🦎  Lizard
  🦎  Lizard poisons 🖖  Spock
  🖖  Spock smashes ✂️  Scissors
  ✂️  Scissors decapitates 🦎  Lizard
  🦎  Lizard eats 📄  Paper
  📄  Paper disproves 🖖  Spock
  🖖  Spock vaporizes 🪨  Rock

GAME MODES:
  • First to 1: Quick game
  • First to 3: Standard match
  • First to 5: Extended match
  • First to 7: Marathon

AI OPPONENTS:

  🧠 ML Agent (Q-Learning - Real Machine Learning!)
  ─────────────────────────────────────────────────
  • Uses Reinforcement Learning (Q-Learning algorithm)
  • Learns through rewards: +1 for wins, -1 for losses
  • Builds a Q-table mapping states → best actions
  • Epsilon-greedy: explores 20% of time, exploits 80%
  • PERSISTS across sessions - gets smarter over time!
  • After ~50 games, becomes well-trained

  📊 Pattern AI (Heuristic - Statistical Analysis)
  ─────────────────────────────────────────────────
  • Uses pattern matching (N-gram detection)
  • Frequency analysis on your last 10 moves
  • Predicts your next move, then counters it
  • Resets each game session
  • Not true ML - just clever statistics

TIPS:
  • Use the first letter of a move as a shortcut (r, p, s, l, v)
  • Your stats and score are saved to the leaderboard
  • Check your move distribution to see if you're predictable!
  • The ML Agent gets harder the more you play!
""")
        input("Press Enter to return to menu...")
        
    def play(self):
        """Main game loop."""
        while True:
            choice = self.show_main_menu()
            
            if choice == "1":
                # Reset for new game
                self.player_score = 0
                self.ai_score = 0
                self.stats = GameStats()
                
                self.setup_game()
                
                # Play rounds until someone wins
                while self.play_round():
                    pass
                    
                self.end_game()
                input("\nPress Enter to return to menu...")
                
            elif choice == "2":
                self.clear_screen()
                self.leaderboard.display()
                input("\nPress Enter to return to menu...")
                
            elif choice == "3":
                self.show_instructions()
                
            elif choice == "4":
                self.clear_screen()
                print("\n👋 Thanks for playing! See you next time!\n")
                break


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """Entry point for the game."""
    try:
        game = RockPaperScissors()
        game.play()
    except KeyboardInterrupt:
        print("\n\n👋 Game interrupted. Thanks for playing!")

if __name__ == "__main__":
    main()
