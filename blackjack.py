import random
import math
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
from itertools import product
import pandas as pd

#############################################
# Card, Deck, and Hand Data Structures
#############################################

class Card:
    def __init__(self, rank, suit):
        self.rank = rank
        self.suit = suit
        
    def value(self):
        # Face cards are worth 10, Aces can be worth 1 or 11
        if self.rank in ['J', 'Q', 'K']:
            return 10
        elif self.rank == 'A':
            return 1  # Aces treated specially in hand evaluation
        else:
            return int(self.rank)
        
    def __str__(self):
        return f"{self.rank}{self.suit}"

class Deck:
    def __init__(self, num_decks=1):
        ranks = [str(i) for i in range(2,10)] + ['10','J','Q','K','A']
        suits = ['♠','♥','♦','♣']
        self.cards = [Card(r,s) for r in ranks for s in suits]*num_decks
        random.shuffle(self.cards)
        
    def deal(self):
        if len(self.cards) < 15:
            self.__init__(len(self.cards) // 52 + 1)
        return self.cards.pop()
    
    def count_remaining(self):
        return len(self.cards)

class Hand:
    def __init__(self):
        self.cards = []
        self.bet = 1.0  # Default bet per hand.

    def add_card(self, card):
        self.cards.append(card)
        
    def values(self):
        total = sum(c.value() for c in self.cards)
        aces = sum(c.rank == 'A' for c in self.cards)
        
        values = [total]
        for _ in range(aces):
            if values[-1] + 10 <= 21:
                values.append(values[-1] + 10)
        return values
    
    def best_value(self):
        v = self.values()
        return max([val for val in v if val <=21] or [min(v)])
    
    def is_bust(self):
        return self.best_value() > 21
    
    def is_pair(self):
        return len(self.cards) == 2 and self.cards[0].rank == self.cards[1].rank
    
    def __str__(self):
        return " ".join(str(c) for c in self.cards) + f" (Value: {self.best_value()}, Bet: {self.bet})"

#############################################
# Blackjack Game Environment
#############################################

class BlackjackGame:
    def __init__(self, num_decks=1):
        self.num_decks = num_decks
        self.deck = Deck(num_decks)
        self.player_hands = [Hand()]  # Player may have multiple hands after splitting
        self.dealer_hand = Hand()
        self.insurance_bet = 0.5  # Default insurance bet
        self.active_hand_index = 0  # track current player hand
        self.surrendered_hands = set()  # track which hands surrendered
        
    def reset(self):
        if self.deck.count_remaining() < 15:
            self.deck = Deck(self.num_decks)
        self.player_hands = [Hand()]
        self.dealer_hand = Hand()
        self.insurance_bet = 0
        self.active_hand_index = 0
        self.surrendered_hands = set()
        
        self.player_hands[0].add_card(self.deck.deal())
        self.dealer_hand.add_card(self.deck.deal())
        self.player_hands[0].add_card(self.deck.deal())
        self.dealer_hand.add_card(self.deck.deal())
        
    def dealer_play(self):
        # Dealer must hit until 17 or more
        while self.dealer_hand.best_value() < 17:
            self.dealer_hand.add_card(self.deck.deal())
        
    def outcome(self, hand_index):
        # Determine outcome for a given player hand
        if hand_index in self.surrendered_hands:
            # Surrender loses half the bet
            return -self.player_hands[hand_index].bet * 0.5
        
        hand = self.player_hands[hand_index]
        player_val = hand.best_value()
        dealer_val = self.dealer_hand.best_value()
        
        if hand.is_bust():
            return -hand.bet
        elif self.dealer_hand.is_bust():
            return hand.bet
        elif player_val > dealer_val:
            return hand.bet
        elif player_val < dealer_val:
            return -hand.bet
        else:
            return 0.0

    def visible_dealer_card(self):
        return self.dealer_hand.cards[0]

    def dealer_shows_ace(self):
        return self.visible_dealer_card().rank == 'A'
    
    def player_can_split(self, hand):
        return hand.is_pair() and len(hand.cards) == 2
    
    def player_can_double(self, hand):
        return len(hand.cards) == 2 and (hand.best_value() >= 9 and hand.best_value() <= 11)
    
    def player_can_surrender(self, hand_index):
        hand = self.player_hands[hand_index]
        return len(hand.cards) == 2 and hand_index not in self.surrendered_hands

#############################################
# Advanced Card Counting with Miscount
#############################################

class AdvancedCardCounter:
    def __init__(self, miscount_prob=0.1, miscount_range=1, forget_prob=0.05):
        self.count = 0
        self.seen_cards = 0
        self.miscount_prob = miscount_prob
        self.miscount_range = miscount_range
        self.forget_prob = forget_prob
        
    def update(self, card: Card):
        if random.random() < self.forget_prob:
            self.seen_cards += 1
            return

        val = card.value()
        increment = 0
        if 2 <= val <= 6:
            increment = 1
        elif val == 10 or card.rank in ['10','J','Q','K','A']:
            increment = -1
        else:
            increment = 0
        
        if random.random() < self.miscount_prob:
            increment += random.randint(-self.miscount_range, self.miscount_range)
        
        self.count += increment
        self.seen_cards += 1
        
    def true_count(self, decks_remaining=1):
        return self.count / max(decks_remaining,1)
        
    def reset(self):
        self.count = 0
        self.seen_cards = 0

#############################################
# Weighted Strategy Player
#############################################

class WeightedStrategyPlayer:
    """
    Weights:
    - split_weight > 1.0: more likely to split
    - double_weight > 1.0: more likely to double
    - insurance_weight > 1.0: more likely to take insurance
    - surrender_weight > 1.0: more likely to surrender if conditions are bad (e.g., player hand < dealer upcard conditions)
    """
    def __init__(self, split_weight=1.0, double_weight=1.0, insurance_weight=1.0, surrender_weight=1.0, aggression=0.0):
        self.split_weight = split_weight
        self.double_weight = double_weight
        self.insurance_weight = insurance_weight
        self.surrender_weight = surrender_weight
        self.aggression = aggression
    
    def decide_action(self, game: BlackjackGame, hand):
        # Insurance decision
        if game.dealer_shows_ace() and self.insurance_weight > 1.0 and game.insurance_bet == 0.0:
            return "I"  # Take insurance
        
        # Surrender decision (if allowed)
        # For simplicity, we decide to surrender if dealer upcard is strong (>=10) and player hand < 15 and surrender_weight>1
        dealer_up = game.visible_dealer_card().value()
        best_val = hand.best_value()
        if game.player_can_surrender(game.active_hand_index) and self.surrender_weight < random.random():
            if dealer_up >= 10 and best_val < 15:
                return "R"  # Surrender
        
        # Split decision
        if game.player_can_split(hand) and self.split_weight < random.random():
            return "SP"
        
        # Double decision
        if game.player_can_double(hand) and self.double_weight < random.random():
            return "D"
        
        # Basic hit/stand logic
        values = hand.values()
        soft = len(values) > 1 and values[-1] <= 21
        if soft:
            if best_val < (18 + (self.aggression * random.random() * 3)): # plays into player aggression
                return "H"
            else:
                return "S"
        else:
            if best_val >= (17 + (self.aggression * random.random() * 3)):
                return "S"
            if 12 <= best_val <= (16 + self.aggression * random.random() * 3) and dealer_up in [2,3,4,5,6]:
                return "S"
            return "H"
    
    def decide(self, game: BlackjackGame):
        hand = game.player_hands[game.active_hand_index]
        return self.decide_action(game, hand)

#############################################
# Interactive Play
#############################################

def play_interactive(num_decks=1):
    game = BlackjackGame(num_decks=num_decks)
    game.reset()
    
    print("Welcome to Blackjack!")
    print(f"Dealer shows: {game.visible_dealer_card()}")
    print(f"Your hand: {game.player_hands[0]}")

    # Offer insurance if dealer shows an Ace
    if game.dealer_shows_ace():
        choice = input("Dealer shows an Ace. Buy insurance? (y/n): ")
        if choice.lower() == 'y':
            game.insurance_bet = game.player_hands[0].bet / 2.0
            print("Insurance taken!")
    
    while game.active_hand_index < len(game.player_hands):
        hand = game.player_hands[game.active_hand_index]
        print(f"\nPlaying Hand #{game.active_hand_index+1}: {hand}")

        # On the player's first action, surrender is allowed
        can_surrender = game.player_can_surrender(game.active_hand_index)
        
        while not hand.is_bust():
            actions = ["[H]it", "[S]tand"]
            if game.player_can_double(hand):
                actions.append("[D]ouble")
            if game.player_can_split(hand):
                actions.append("[SP]lit")
            if can_surrender:
                actions.append("[R] Surrender")
            
            print("Actions: " + ", ".join(actions))
            action = input("Your move: ").strip().upper()
            
            if action == 'H':
                hand.add_card(game.deck.deal())
                print(f"You drew: {hand.cards[-1]}")
                print(f"Your hand: {hand}")
                if hand.is_bust():
                    print("You busted!")
                # After first action, surrender no longer allowed
                can_surrender = False
                continue
            elif action == 'S':
                print("You stand.")
                can_surrender = False
                break
            elif action == 'D' and game.player_can_double(hand):
                hand.bet *= 2
                new_card = game.deck.deal()
                hand.add_card(new_card)
                print(f"You drew: {new_card} after doubling.")
                print(f"Your hand: {hand}")
                can_surrender = False
                break
            elif action == 'SP' and game.player_can_split(hand):
                new_hand = Hand()
                new_hand.bet = hand.bet
                card_b = hand.cards.pop()
                new_hand.add_card(card_b)
                game.player_hands.append(new_hand)
                hand.add_card(game.deck.deal())
                new_hand.add_card(game.deck.deal())
                print(f"Splitting... Now have:\n Hand 1: {hand}\n Hand 2: {new_hand}")
                can_surrender = False
                break
            elif action == 'R' and can_surrender:
                print("You surrendered.")
                game.surrendered_hands.add(game.active_hand_index)
                break
            else:
                print("Invalid or unavailable action.")
        
        game.active_hand_index += 1
    
    # Dealer plays
    game.dealer_play()
    print(f"\nDealer's hand: {game.dealer_hand}")

    # Check dealer blackjack for insurance
    dealer_val = game.dealer_hand.best_value()
    dealer_blackjack = (dealer_val == 21 and len(game.dealer_hand.cards) == 2)

    if dealer_blackjack:
        print("Dealer has blackjack!")
        if game.insurance_bet > 0:
            print(f"You win {2*game.insurance_bet} from insurance.")
            insurance_result = 2*game.insurance_bet
        else:
            insurance_result = 0
    else:
        # Lose insurance otherwise
        insurance_result = -game.insurance_bet

    total_winnings = insurance_result
    for i, hand in enumerate(game.player_hands):
        res = game.outcome(i)
        if res > 0:
            print(f"Hand #{i+1}: You win {res}!")
        elif res < 0:
            if i in game.surrendered_hands:
                print(f"Hand #{i+1}: You surrendered, losing half your bet ({-res}).")
            else:
                print(f"Hand #{i+1}: You lose {-res}.")
        else:
            print(f"Hand #{i+1}: Push.")
        total_winnings += res
    
    print(f"Net: {total_winnings}")

#############################################
# CSV Logging Function
#############################################

def write_to_csv(filename, headers, data):
    """Write simulation data to a CSV file."""
    file_exists = os.path.isfile(filename)
    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        # Write headers only if the file doesn't already exist
        if not file_exists:
            writer.writerow(headers)
        writer.writerows(data)

#############################################
# Single Hand Simulation
#############################################

def play_single_hand_sim(game, player_strategy, card_counter=None, game_id=0):
    """
    Simulate a single blackjack hand, log data, and return the outcome.
    Logs the following for each hand:
    - Game ID
    - Hand ID
    - Player Action
    - Bet Amount
    - Outcome (Win, Lose, Push)
    - Net Result
    - True Count (if card counting)
    """
    game.reset()
    logs = []
    if card_counter:
        for c in game.player_hands[0].cards + game.dealer_hand.cards:
            card_counter.update(c)
    
    # Initial decision for insurance/surrender/split/double?
    decisions = []
    queue = [(0, player_strategy.decide(game))]

    surrendered_hands = set()

    while queue:
        hand_index, action = queue.pop(0)
        if hand_index in surrendered_hands:
            continue
        
        hand = game.player_hands[hand_index]

        # Log the initial action
        log_entry = {
            "Game ID": game_id,
            "Hand ID": hand_index,
            "Action": action,
            "Bet": hand.bet,
            "Outcome": None,
            "Net Result": None,
            "True Count": card_counter.true_count(game.deck.count_remaining() / 52) if card_counter else None,
        }

        # Insurance
        if action == "I" and game.dealer_shows_ace() and game.insurance_bet == 0.0:
            game.insurance_bet = hand.bet / 2.0
        
        # Surrender
        if action == "R" and game.player_can_surrender(hand_index):
            surrendered_hands.add(hand_index)
            log_entry["Outcome"] = "Surrender"
            log_entry["Net Result"] = -hand.bet * 0.5
            logs.append(log_entry)
            continue
        
        # Split
        if action == "SP" and game.player_can_split(hand):
            new_hand = Hand()
            new_hand.bet = hand.bet
            card_b = hand.cards.pop()
            new_hand.add_card(card_b)
            game.player_hands.append(new_hand)
            hand.add_card(game.deck.deal())
            new_hand.add_card(game.deck.deal())
            queue.append((hand_index, player_strategy.decide(game)))
            queue.append((len(game.player_hands)-1, player_strategy.decide(game)))
            continue
        
        # Double
        if action == "D" and game.player_can_double(hand):
            hand.bet *= 2
            new_card = game.deck.deal()
            hand.add_card(new_card)
            if card_counter:
                card_counter.update(new_card)
            log_entry["Action"] = "Double"
            log_entry["Outcome"] = "Stand"
            logs.append(log_entry)
            continue
        
        # Hit/Stand Logic
        while not hand.is_bust():
            a = player_strategy.decide(game)
            if a == "H":
                new_card = game.deck.deal()
                hand.add_card(new_card)
                if card_counter:
                    card_counter.update(new_card)
                if hand.is_bust():
                    log_entry["Outcome"] = "Bust"
                    log_entry["Net Result"] = -hand.bet
                    logs.append(log_entry)
                    break
            else:
                log_entry["Action"] = "Stand"
                logs.append(log_entry)
                break
    
    # Dealer plays
    game.dealer_play()
    dealer_val = game.dealer_hand.best_value()
    dealer_blackjack = (dealer_val == 21 and len(game.dealer_hand.cards) == 2)

    total_result = 0.0
    if dealer_blackjack and game.insurance_bet > 0:
        total_result += 2 * game.insurance_bet
    else:
        total_result -= game.insurance_bet
    
    for i, hand in enumerate(game.player_hands):
        if i in surrendered_hands:
            total_result += -hand.bet * 0.5
        else:
            outcome = game.outcome(i)
            total_result += outcome
            logs[i]["Outcome"] = "Win" if outcome > 0 else "Lose" if outcome < 0 else "Push"
            logs[i]["Net Result"] = outcome

    return total_result, logs

#############################################
# Simulation Function
#############################################

def simulate_strategy(num_hands=1000, strategy=WeightedStrategyPlayer(), counting=False, num_decks=6, output_csv="blackjack_results.csv"):
    game = BlackjackGame(num_decks=num_decks)
    card_counter = AdvancedCardCounter() if counting else None
    results = []
    csv_logs = []
    headers = ["Game ID", "Hand ID", "Action", "Bet", "Outcome", "Net Result", "True Count"]

    for i in range(num_hands):
        result, logs = play_single_hand_sim(game, strategy, card_counter, i)
        results.append(result)
        csv_logs.extend(logs) 

    #write_to_csv(output_csv, csv_logs[0].keys(), [list(d.values()) for d in csv_logs])

    avg_return = np.mean(results)
    win_rate = sum(1 for r in results if r > 0) / num_hands
    lose_rate = sum(1 for r in results if r < 0) / num_hands
    push_rate = sum(1 for r in results if r == 0) / num_hands

    return win_rate, lose_rate, push_rate, avg_return

#############################################
# Main Functions
#############################################

def play_hand():
    play_interactive(num_decks=6)

def simulate():
    output_file = "blackjack_results.csv"
    w, l, p, avg = simulate_strategy(
        num_hands=1000000,
        strategy=WeightedStrategyPlayer(split_weight=1.5, double_weight=2.0, insurance_weight=1.2, surrender_weight=1.5),
        counting=True,
        num_decks=6,
    )

    print("Simulation Results:")
    print(f"Win Rate: {w * 100:.2f}%")
    print(f"Lose Rate: {l * 100:.2f}%")
    print(f"Push Rate: {p * 100:.2f}%")
    print(f"Average Return: {avg:.2f}")

def simulate_multiple():
    output_file = "blackjack_results.csv"
    headers = ["Split Weight", "Double Weight", "Insurance Weight", "Surrender Weight","Aggression Weight", "Win Rate", "Lose Rate", "Push Rate", "Average Return"]
    data = []

    for split_weight in np.arange(0.0, 2.1, 0.1):
        for double_weight in np.arange(0.0, 2.1, 0.1):
            for insurance_weight in np.arange(0.0, 2.1, 0.1):
                for surrender_weight in np.arange(0.0, 2.1, 0.1):
                    for aggression in np.arange(0.0, 2.1, 0.1):
                        w, l, p, avg = simulate_strategy(
                            num_hands=1000,
                            strategy=WeightedStrategyPlayer(split_weight=split_weight, double_weight=double_weight, insurance_weight=insurance_weight, surrender_weight=surrender_weight, aggression=aggression),
                            counting=True,
                            num_decks=6,
                        )
                        data.append([split_weight, double_weight, insurance_weight, surrender_weight, aggression, w, l, p, avg])
                        print(f"Split: {split_weight}, Double: {double_weight}, Insurance: {insurance_weight}, Surrender: {surrender_weight}, Aggression: {aggression} -> Win Rate: {w * 100:.2f}%, Lose Rate: {l * 100:.2f}%, Push Rate: {p * 100:.2f}%, Average Return: {avg:.2f}")

    write_to_csv(output_file, headers, data)
    print("Simulation complete. Results written to blackjack_results.csv.")

#############################################
# Card Counting Simulations
#############################################

def simulate_one_hand(game, strategy, card_counter=None):
    """
    Simulate a single hand deal from the current game state (already set) with given strategy.
    card_counter: AdvancedCardCounter or None
    """
    # Update counter with initial seen cards
    if card_counter:
        for c in game.player_hands[0].cards + game.dealer_hand.cards:
            card_counter.update(c)

    # Player actions
    while True:
        action = strategy.decide(game)
        if action == "H":
            new_card = game.deck.deal()
            game.player_hands[0].add_card(new_card)
            if card_counter:
                card_counter.update(new_card)
            if game.player_hands[0].is_bust():
                break
        elif action == "S":
            break
        elif action == "D" and game.player_can_double(game.player_hands[0]):
            game.player_hands[0].bet *= 2
            new_card = game.deck.deal()
            game.player_hands[0].add_card(new_card)
            if card_counter:
                card_counter.update(new_card)
            break
        elif action == "R" and game.player_can_surrender(0):
            game.surrendered_hands.add(0)
            break
        elif action == "SP" and game.player_can_split(game.player_hands[0]):
            # For simplicity, just handle one split scenario
            new_hand = Hand()
            new_hand.bet = game.player_hands[0].bet
            card_b = game.player_hands[0].cards.pop()
            new_hand.add_card(card_b)
            game.player_hands.append(new_hand)
            # Deal new cards
            game.player_hands[0].add_card(game.deck.deal())
            game.player_hands[1].add_card(game.deck.deal())
            # For a fair comparison, just stand on both hands after split for simplicity
            break
        else:
            # If action not recognized or not possible, stand
            break

    # Dealer plays
    game.dealer_play()
    
    # Outcome
    results = []
    if len(game.player_hands) > 1:
        # Handle split scenario
        for i, h in enumerate(game.player_hands):
            results.append(game.outcome(i))
    else:
        results.append(game.outcome(0))
    return sum(results)

def create_card(rank):
    # rank given as integer: 2-10 normal, 11 represents Ace
    if rank == 11:
        return Card('A', '♠')
    else:
        return Card(str(rank), '♠')


def simulate_strategy_over_all_hands(strategy_params, num_hands=1000, num_decks=6, forget_prob=0.0, morph_range=0.0, output_file="strategy_over_all_hands.csv"):
    """
    Simulate a given strategy over all player hands (2-card combos 2-10 each) and all dealer upcards (2-11),
    with card counting, forget_prob, morph_range.
    Card counting applied with given forget_prob and morph_range for miscount.
    """

    # Initialize logging
    headers = ["Split", "Double", "Insurance", "Surrender", "Aggression", "Forget_Prob", "Morph_Range", 
               "Dealer_Upcard", "Player_Card1", "Player_Card2", "Win%", "Lose%", "Push%", "Average_Return"]
    
    data = []

    # Construct strategy
    strategy = WeightedStrategyPlayer(
        split_weight=strategy_params['Split'],
        double_weight=strategy_params['Double'],
        insurance_weight=strategy_params['Insurance'],
        surrender_weight=strategy_params['Surrender'],
        aggression=strategy_params['Aggression']
    )

    # Possible starting hands and dealer upcards
    player_cards = [(i,j) for i in range(2,11) for j in range(2,11)]
    dealer_upcards = range(2,12)  # 11 represents Ace

    for dealer_up in dealer_upcards:
        for pc1, pc2 in player_cards:
            results = []
            # Run multiple trials for statistical averaging
            for _ in range(num_hands):
                game = BlackjackGame(num_decks=num_decks)
                game.reset()

                # Force the player's initial hand and dealer's upcard
                # Clear and redeal:
                # Replace initial deal with forced cards:
                game.player_hands[0].cards = [create_card(pc1), create_card(pc2)]
                game.dealer_hand.cards = [create_card(dealer_up)]
                # Deal one more card for dealer (hidden)
                # Random card for dealer second card:
                dc2 = game.deck.deal()
                game.dealer_hand.add_card(dc2)

                # Create a card counter with given forget and morph adjustments
                card_counter = AdvancedCardCounter(miscount_prob=0.1, miscount_range=int(morph_range*10), forget_prob=forget_prob)
                # Adjust the logic to incorporate morphing: We will just run the simulation normally. 
                # Morphing is simulated as part of card_counter miscount_range and forget_prob.

                outcome = simulate_one_hand(game, strategy, card_counter=card_counter)
                results.append(outcome)

            wins = sum(1 for r in results if r > 0)
            loses = sum(1 for r in results if r < 0)
            pushes = sum(1 for r in results if r == 0)
            avg_return = np.mean(results)

            data.append([
                strategy_params['Split'], strategy_params['Double'], strategy_params['Insurance'],
                strategy_params['Surrender'], strategy_params['Aggression'], forget_prob, morph_range,
                dealer_up, pc1, pc2,
                wins/num_hands, loses/num_hands, pushes/num_hands, avg_return
            ])

    write_to_csv(output_file, headers, data)


def run_top_10_strategies_simulations():
    # Load top 10 strategies
    top_10_df = pd.read_csv("top_10_return_rates.csv")

    # Baseline: Use card counting with the exact parameters found, no forget/morph
    for idx, row in top_10_df.iterrows():
        strategy_params = {
            'Split': row['Split'],
            'Double': row['Double'],
            'Insurance': row['Insurance'],
            'Surrender': row['Surrender'],
            'Aggression': row['Aggression']
        }
        print(f"Simulating top strategy #{idx+1} without morphing/forgetting...")
        simulate_strategy_over_all_hands(strategy_params,
                                         num_hands=100,  # Adjust as needed
                                         num_decks=6,
                                         forget_prob=0.0,
                                         morph_range=0.0,
                                         output_file="top_10_strategies_baseline.csv")

    # Also simulate the base strategy (all params = 1.0) with card counting
    base_strategy_params = {
        'Split': 1.0,
        'Double': 1.0,
        'Insurance': 1.0,
        'Surrender': 1.0,
        'Aggression': 1.0
    }
    print("Simulating base 1.0 strategy without morphing/forgetting...")
    simulate_strategy_over_all_hands(base_strategy_params,
                                     num_hands=100,
                                     num_decks=6,
                                     forget_prob=0.0,
                                     morph_range=0.0,
                                     output_file="base_strategy_baseline.csv")

    # Now do the same but with forget and morph from 0.0 to 0.25 in increments of 0.05
    forget_probs = np.arange(0.0, 0.3, 0.05)
    morph_ranges = np.arange(0.0, 0.3, 0.05)

    for idx, row in top_10_df.iterrows():
        strategy_params = {
            'Split': row['Split'],
            'Double': row['Double'],
            'Insurance': row['Insurance'],
            'Surrender': row['Surrender'],
            'Aggression': row['Aggression']
        }
        for fp in forget_probs:
            for mr in morph_ranges:
                print(f"Simulating top strategy #{idx+1} with forget={fp:.2f}, morph={mr:.2f}...")
                simulate_strategy_over_all_hands(strategy_params,
                                                 num_hands=100,
                                                 num_decks=6,
                                                 forget_prob=fp,
                                                 morph_range=mr,
                                                 output_file="top_10_strategies_forget_morph.csv")

    # Also simulate the base 1.0 strategy with forget/morph variations
    for fp in forget_probs:
        for mr in morph_ranges:
            print(f"Simulating base 1.0 strategy with forget={fp:.2f}, morph={mr:.2f}...")
            simulate_strategy_over_all_hands(base_strategy_params,
                                             num_hands=100,
                                             num_decks=6,
                                             forget_prob=fp,
                                             morph_range=mr,
                                             output_file="base_strategy_forget_morph.csv")


if __name__ == "__main__":
    run_top_10_strategies_simulations()