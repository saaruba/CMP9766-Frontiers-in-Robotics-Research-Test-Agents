#
# Frontiers in Robotics Research, 2025-2026
# CMP9766 GridWorld Interactive Reinforcement Learning
#
# Query-based agent extension of the workshop simulation
#
# Run with:     python query_based_agent.py
#
# May need following dependencies (if pip is installed):
#   pip install numpy
#   pip install matplotlib
#
# Two classes in this file:
#  1. State: the board/maze
#  2. QueryBasedAgent: asks for action help only when uncertain
#


import os
import numpy as np
import matplotlib.pyplot as plt

# global variables
# simulation parameters
N_QUERY_AGENT = 15         #number of episodes of QueryBasedAgent to perform
EXPLORE = 0.3              #exploration rate retained from the workshop agent
MANUAL_FEEDBACK = 0.1      #reward feedback from human: + and -
NEUTRAL_FEEDBACK = 0.05    #if no feedback, this reward applied (+)
CONFIDENCE_THRESHOLD = 0.05
LOGGING = True             #set full logging to terminal or not...
PLOT_FOLDER = "query_based_agent_plots"

# maze setup
BOARD_ROWS = 3
BOARD_COLS = 4
WIN_STATE = (0, 3)
LOSE_STATE = (1, 3)
OBSTACLE = (1, 1)
START = (2, 0)             #third row, first column


##########################################################
# The maze environment
##########################################################
class State:
    def __init__(self, state=START):
        self.board = np.zeros([BOARD_ROWS, BOARD_COLS])
        self.board[OBSTACLE] = -1
        self.state = state
        self.isEnd = False

    def giveReward(self):
        if self.state == WIN_STATE:
            return 1
        elif self.state == LOSE_STATE:
            return -1
        else:
            return 0

    def isEndFunc(self):
        if (self.state == WIN_STATE) or (self.state == LOSE_STATE):
            self.isEnd = True

    def nxtPosition(self, action):
        """
        action: up, down, left, right
        -------------
        0 | 1 | 2 | 3 |
        1 |
        2 |
        return next position
        """
        if action == "up":
            nxtState = (self.state[0] - 1, self.state[1])
        elif action == "down":
            nxtState = (self.state[0] + 1, self.state[1])
        elif action == "left":
            nxtState = (self.state[0], self.state[1] - 1)
        else:
            nxtState = (self.state[0], self.state[1] + 1)
        # if next state legal
        if (nxtState[0] >= 0) and (nxtState[0] < BOARD_ROWS):
            if (nxtState[1] >= 0) and (nxtState[1] < BOARD_COLS):
                if nxtState != OBSTACLE:
                    return nxtState
        return self.state

    def showBoard(self):
        self.board[self.state] = 1
        for i in range(0, BOARD_ROWS):
            print('-----------------')
            out = '| '
            for j in range(0, BOARD_COLS):
                if self.board[i, j] == 1:
                    token = 'o'
                if self.board[i, j] == -1:
                    token = 'X'
                if self.board[i, j] == 0:
                    token = ' '
                out += token + ' | '
            print(out)
        print('-----------------')


##########################################################
# Query-based Interactive RL agent
##########################################################
class QueryBasedAgent:
    """
    Query-based learning lets the agent learn by itself and request human
    action guidance only when its state-value estimates are uncertain.

    Unlike IRLAgentPlus, which asks the human to judge every proposed action,
    this agent asks for an action only when its confidence is low. It still
    requests simple good/bad feedback after each reached state.
    """

    def __init__(self):
        self.states = []
        self.numStates = []
        self.rewards = []
        self.cumulativeReward = []
        self.queryCounts = []
        self.autonomousCounts = []
        self.actions = ["up", "down", "left", "right"]
        self.State = State()
        self.lr = 0.2
        self.exp_rate = EXPLORE
        self.human_queries = 0
        self.autonomous_actions = 0

        # initial state reward
        self.state_values = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.state_values[(i, j)] = 0  # set initial value to 0

    def legalActions(self):
        legal_actions = []
        for action in self.actions:
            if self.State.nxtPosition(action) != self.State.state:
                legal_actions.append(action)
        return legal_actions

    def chooseAction(self):
        action_values = {}
        for action in self.actions:
            next_state = self.State.nxtPosition(action)
            action_values[action] = self.state_values[next_state]

        ordered_values = sorted(action_values.values(), reverse=True)
        best_value = ordered_values[0]
        second_best_value = ordered_values[1]

        # Confidence is the gap between the best and second-best predictions.
        # The agent queries when all predictions are near zero (new state), or
        # when the two best actions are too close to distinguish confidently.
        all_values_near_zero = all(
            abs(value) <= CONFIDENCE_THRESHOLD for value in action_values.values()
        )
        confidence = best_value - second_best_value
        uncertain = all_values_near_zero or confidence < CONFIDENCE_THRESHOLD

        if uncertain:
            self.State.showBoard()
            print("Possible actions and predicted next-state values:")
            for possible_action in self.actions:
                print("  {}: {}".format(
                    possible_action,
                    round(action_values[possible_action], 3)
                ))
            action = input(
                "Agent is uncertain. Which action should it take? "
                "(u)p, (d)own, (l)eft or (r)ight: "
            ).strip().lower()
            self.human_queries += 1

            short_actions = {
                "u": "up",
                "d": "down",
                "l": "left",
                "r": "right"
            }
            if action in short_actions:
                action = short_actions[action]

            if action not in self.actions:
                legal_actions = self.legalActions()
                action = np.random.choice(legal_actions)
                print("Invalid input. Random legal action chosen:", action)
        else:
            # Query-based exploration replaces blind epsilon-random actions:
            # once confident, the agent exploits its best learned action.
            mx_nxt_reward = -99999
            action = ""
            for possible_action in self.actions:
                nxt_reward = action_values[possible_action]
                if nxt_reward >= mx_nxt_reward:
                    action = possible_action
                    mx_nxt_reward = nxt_reward
            self.autonomous_actions += 1
            if LOGGING:
                print("Agent is confident. Autonomous action chosen:", action)
                print("Confidence:", round(confidence, 3))

        return action

    def takeAction(self, action):
        position = self.State.nxtPosition(action)
        return State(state=position)

    def reset(self):
        self.states = []
        self.State = State()
        self.human_queries = 0
        self.autonomous_actions = 0

    def play(self, rounds=3):
        i = 0
        print("")
        print("QueryBasedAgent START")
        print("")
        stepCounter = 0
        while i < rounds:
            # to the end of game back propagate reward
            if self.State.isEnd:
                reward = self.State.giveReward()
                self.rewards.append(reward)
                self.state_values[self.State.state] = reward
                print("Episode ", i, ": ")
                print("--------------------- End Reward:", reward)
                print("--------------------- Num Steps Used: ", stepCounter)
                print("--------------------- Human Queries: ", self.human_queries)
                print("--------------------- Autonomous Actions: ", self.autonomous_actions)

                for state in reversed(self.states):
                    reward = self.state_values[state] + self.lr * (
                        reward - self.state_values[state]
                    )
                    self.state_values[state] = round(reward, 3)

                self.numStates.append(stepCounter)
                self.queryCounts.append(self.human_queries)
                self.autonomousCounts.append(self.autonomous_actions)
                self.reset()
                self.showValues()
                stepCounter = 0
                i += 1
            else:
                print("____________________________________________________")
                stepCounter += 1
                action = self.chooseAction()
                self.states.append(self.State.nxtPosition(action))
                current_state = self.State.state
                if LOGGING:
                    print("  current position {} action {}".format(
                        current_state, action
                    ))

                self.State = self.takeAction(action)
                self.State.isEndFunc()
                if LOGGING:
                    print("    |--> next state", self.State.state)
                    self.State.showBoard()

                feedback = input(
                    "      is this new state (g)ood or (b)ad to be in: "
                ).strip().lower()
                if feedback == "g":
                    human_reward = MANUAL_FEEDBACK
                elif feedback == "b":
                    human_reward = -MANUAL_FEEDBACK
                else:
                    human_reward = NEUTRAL_FEEDBACK

                # V(s) = V(s) + lr * (human_reward - V(s))
                reward = self.state_values[self.State.state] + self.lr * (
                    human_reward - self.state_values[self.State.state]
                )
                self.state_values[self.State.state] = round(reward, 3)

        self.finalSummary(rounds)

    def showValues(self):
        for i in range(0, BOARD_ROWS):
            print("-------------------------------------")
            out = '| '
            for j in range(0, BOARD_COLS):
                out += str(self.state_values[(i, j)]).ljust(6) + ' | '
            print(out)
        print("-------------------------------------")
        print(self.numStates)
        print("")

    def cumulativeRewards(self):
        self.cumulativeReward = [0]
        for reward in self.rewards:
            self.cumulativeReward.append(
                self.cumulativeReward[-1] + reward
            )

    def finalSummary(self, rounds):
        total_steps = sum(self.numStates)
        average_steps = total_steps / rounds if rounds > 0 else 0
        print("_________________________________________________")
        print("")
        print("FINAL SUMMARY")
        print("Total episodes:", rounds)
        print("Total human queries:", sum(self.queryCounts))
        print("Total autonomous actions:", sum(self.autonomousCounts))
        print("Average steps per episode:", round(average_steps, 2))
        print("Success count:", self.rewards.count(1))
        print("Failure count:", self.rewards.count(-1))
        print("Final state-value table:")
        self.showValues()

    def resultsPlots(self):
        self.cumulativeRewards()
        os.makedirs(PLOT_FOLDER, exist_ok=True)

        plt.figure()
        episodes = np.arange(len(self.numStates))
        plt.fill_between(episodes, self.numStates, 0, alpha=0.4)
        plt.plot(episodes, self.numStates, 'o-')
        plt.title("Number of steps per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Number of steps")
        plt.savefig(os.path.join(PLOT_FOLDER, "steps_per_episode.png"))
        plt.show()

        plt.figure()
        episodes = np.arange(len(self.rewards))
        plt.fill_between(episodes, self.rewards, 0, alpha=0.4)
        plt.plot(episodes, self.rewards, 'o-')
        plt.title("Reward per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Reward at end of episode")
        plt.savefig(os.path.join(PLOT_FOLDER, "reward_per_episode.png"))
        plt.show()

        plt.figure()
        episodes = np.arange(len(self.cumulativeReward))
        plt.fill_between(episodes, self.cumulativeReward, 0, alpha=0.4)
        plt.plot(episodes, self.cumulativeReward, 'o-')
        plt.title("Cumulative reward")
        plt.xlabel("Episode number")
        plt.ylabel("Total reward")
        plt.savefig(os.path.join(PLOT_FOLDER, "cumulative_reward.png"))
        plt.show()

        plt.figure()
        episodes = np.arange(len(self.queryCounts))
        plt.fill_between(episodes, self.queryCounts, 0, alpha=0.4)
        plt.plot(episodes, self.queryCounts, 'o-')
        plt.title("Number of human queries per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Number of human queries")
        plt.savefig(os.path.join(PLOT_FOLDER, "human_queries_per_episode.png"))
        plt.show()

        plt.figure()
        episodes = np.arange(len(self.autonomousCounts))
        plt.fill_between(episodes, self.autonomousCounts, 0, alpha=0.4)
        plt.plot(episodes, self.autonomousCounts, 'o-')
        plt.title("Number of autonomous actions per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Number of autonomous actions")
        plt.savefig(os.path.join(PLOT_FOLDER, "autonomous_actions_per_episode.png"))
        plt.show()

        print("Graph outputs saved in folder:", PLOT_FOLDER)


##########################################################
# Main
##########################################################
if __name__ == "__main__":
    agent = QueryBasedAgent()
    agent.play(N_QUERY_AGENT)
    agent.resultsPlots()
