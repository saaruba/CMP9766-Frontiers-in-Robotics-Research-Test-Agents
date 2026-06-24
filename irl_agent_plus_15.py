#
# Frontiers in Robotics Research, 2025-2026
# Paul Baxter
# Workshop Session 3, Part 2
#
# Extending the IRLAgent in the session 3, part 1 simulation
#
# Run with:     python irl_agent_plus_15.py
#
# May need following dependencies (if pip is installed):
#   pip install numpy
#   pip install matplotlib
#
# Two classes in this file:
#  1. State: the board/maze (same as in session 2)
#  2. IRLAgentPlus: a slightly extended IRL agent, to be explored
#


import os
import numpy as np
import matplotlib.pyplot as plt

# global variables
# simulation parameters
N_IRLAGENT = 15         #number of iterations of IRLplus to perform
EXPLORE = 0.3           #the explore proportion: (1-EXPLORE) for exploit
MANUAL_FEEDBACK = 0.1   #reward feedback from human: + and -
NEUTRAL_FEEDBACK = 0.05 #if no feedback, this reward applied (+)
LOGGING = True          #set full logging to terminal or not...
PLOT_FOLDER = "irl_agent_plus_plots"

# maze setup - leave alone for now
BOARD_ROWS = 3
BOARD_COLS = 4
WIN_STATE = (0, 3)
LOSE_STATE = (1, 3)
START = (2, 0)          #third row, first column


##########################################################
# The maze environment
##########################################################
class State:
    def __init__(self, state=START):
        self.board = np.zeros([BOARD_ROWS, BOARD_COLS])
        self.board[1, 1] = -1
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
        if (nxtState[0] >= 0) and (nxtState[0] <= 2):
            if (nxtState[1] >= 0) and (nxtState[1] <= 3):
                if nxtState != (1, 1):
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
# Extended Interactive RL agent
##########################################################
class IRLAgentPlus:

    def __init__(self):
        self.states = []
        self.numStates = []
        self.rewards = []
        self.cumulativeReward = []
        self.actionFeedbackCounts = []
        self.stateFeedbackCounts = []
        self.rejectedActionCounts = []
        self.actions = ["up", "down", "left", "right"]
        self.State = State()
        self.lr = 0.2
        self.exp_rate = EXPLORE

        # initial state reward
        self.state_values = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.state_values[(i, j)] = 0  # set initial value to 0

    def chooseAction(self, rand=False, actAvoid=0):
        mx_nxt_reward = -99999   #large and negative for negative state values
        action = ""

        if rand == True:
            flag = True
            while flag:
                action = np.random.choice(self.actions)
                if action == actAvoid:
                    flag = True
                else:
                    flag = False
            return action

        # standard explore/exploit action selection
        if np.random.uniform(0, 1) <= self.exp_rate:
            action = np.random.choice(self.actions)
        else:
            # greedy action
            for possible_action in self.actions:
                nxt_reward = self.state_values[
                    self.State.nxtPosition(possible_action)
                ]
                if nxt_reward >= mx_nxt_reward:
                    action = possible_action
                    mx_nxt_reward = nxt_reward
        return action

    def takeAction(self, action):
        position = self.State.nxtPosition(action)
        return State(state=position)

    def reset(self):
        self.states = []
        self.State = State()

    def play(self, rounds=3):
        i = 0
        print("")
        print("IRLAgentPlus START")
        print("")
        stepCounter = 0
        action_feedback_count = 0
        state_feedback_count = 0
        rejected_action_count = 0

        while i < rounds:
            # to the end of game back propagate reward
            if self.State.isEnd:
                reward = self.State.giveReward()
                self.rewards.append(reward)
                self.state_values[self.State.state] = reward
                print("Episode ", i, ": ")
                print("--------------------- End Reward:", reward)
                print("--------------------- Num Steps Used: ", stepCounter)
                print("--------------------- Action Feedbacks: ",
                      action_feedback_count)
                print("--------------------- State Feedbacks: ",
                      state_feedback_count)
                print("--------------------- Rejected Actions: ",
                      rejected_action_count)

                for state in reversed(self.states):
                    reward = self.state_values[state] + self.lr * (
                        reward - self.state_values[state]
                    )
                    self.state_values[state] = round(reward, 3)

                self.numStates.append(stepCounter)
                self.actionFeedbackCounts.append(action_feedback_count)
                self.stateFeedbackCounts.append(state_feedback_count)
                self.rejectedActionCounts.append(rejected_action_count)
                self.reset()
                self.showValues()

                stepCounter = 0
                action_feedback_count = 0
                state_feedback_count = 0
                rejected_action_count = 0
                i += 1
            else:
                print("____________________________________________________")
                stepCounter += 1
                if LOGGING:
                    self.State.showBoard()

                action = self.chooseAction()
                print("Next action chosen: ", action)

                # allow user to judge the proposed action
                feedback = input(
                    "      *will* this action be g(ood) or b(ad): "
                )
                action_feedback_count += 1
                if feedback == "g":
                    action = action
                elif feedback == "b":
                    # choose a new action, not the rejected action
                    action = self.chooseAction(True, action)
                    rejected_action_count += 1
                else:
                    # not recognised, assume okay, so carry on
                    action = action

                # append trace
                self.states.append(self.State.nxtPosition(action))
                current_state = self.State.state
                if LOGGING:
                    print("  current position {} action {}".format(
                        current_state, action
                    ))

                # by taking the action, it reaches the next state
                self.State = self.takeAction(action)
                self.State.isEndFunc()
                if LOGGING:
                    print("    |--> next state", self.State.state)

                # allow user to define reward for the reached state
                self.State.showBoard()
                feedback = input(
                    "      is this new state (g)ood or (b)ad to be in: "
                )
                state_feedback_count += 1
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
        total_action_feedbacks = sum(self.actionFeedbackCounts)
        total_state_feedbacks = sum(self.stateFeedbackCounts)
        total_rejected_actions = sum(self.rejectedActionCounts)
        total_human_interactions = (
            total_action_feedbacks + total_state_feedbacks
        )
        average_steps = sum(self.numStates) / rounds if rounds > 0 else 0

        print("_________________________________________________")
        print("")
        print("FINAL SUMMARY")
        print("Total episodes:", rounds)
        print("Total action feedbacks:", total_action_feedbacks)
        print("Total state feedbacks:", total_state_feedbacks)
        print("Total rejected actions:", total_rejected_actions)
        print("Total human interactions:", total_human_interactions)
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
        episodes = np.arange(len(self.actionFeedbackCounts))
        plt.fill_between(episodes, self.actionFeedbackCounts, 0, alpha=0.4)
        plt.plot(episodes, self.actionFeedbackCounts, 'o-')
        plt.title("Number of action feedbacks per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Number of action feedbacks")
        plt.savefig(os.path.join(
            PLOT_FOLDER, "action_feedbacks_per_episode.png"
        ))
        plt.show()

        plt.figure()
        episodes = np.arange(len(self.stateFeedbackCounts))
        plt.fill_between(episodes, self.stateFeedbackCounts, 0, alpha=0.4)
        plt.plot(episodes, self.stateFeedbackCounts, 'o-')
        plt.title("Number of state feedbacks per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Number of state feedbacks")
        plt.savefig(os.path.join(
            PLOT_FOLDER, "state_feedbacks_per_episode.png"
        ))
        plt.show()

        plt.figure()
        episodes = np.arange(len(self.rejectedActionCounts))
        plt.fill_between(episodes, self.rejectedActionCounts, 0, alpha=0.4)
        plt.plot(episodes, self.rejectedActionCounts, 'o-')
        plt.title("Number of rejected actions per episode")
        plt.xlabel("Episode number")
        plt.ylabel("Number of rejected actions")
        plt.savefig(os.path.join(
            PLOT_FOLDER, "rejected_actions_per_episode.png"
        ))
        plt.show()

        print("Graph outputs saved in folder: irl_agent_plus_plots")


##########################################################
# Main
##########################################################
if __name__ == "__main__":
    irlp = IRLAgentPlus()
    irlp.play(N_IRLAGENT)

    print("_________________________________________________")
    print("")
    print("IRLAgentPlus:", N_IRLAGENT, "iterations")
    irlp.showValues()
    print("")
    irlp.resultsPlots()
    print("")
