#
# Frontiers in Robotics Research, 2025-2026
# Final comparison of Query-Based Agent and IRLAgentPlus
#
# Run both agents first, then copy their 15-episode result lists below.
# Cumulative reward lists should contain one value per episode.
#


import os
import numpy as np
import matplotlib.pyplot as plt


##########################################################
# Enter the Query-Based Agent results here
##########################################################
QUERY_STEPS = []
QUERY_REWARDS = []
QUERY_CUMULATIVE_REWARDS = []
QUERY_HUMAN_QUERIES = []
QUERY_STATE_FEEDBACKS = []
QUERY_AUTONOMOUS_ACTIONS = []


##########################################################
# Enter the IRLAgentPlus results here
##########################################################
IRL_STEPS = []
IRL_REWARDS = []
IRL_CUMULATIVE_REWARDS = []
IRL_ACTION_FEEDBACKS = []
IRL_STATE_FEEDBACKS = []
IRL_REJECTED_ACTIONS = []


COMPARISON_FOLDER = "comparison_results"
PREFERRED_EPISODES = 15
QUERY_COLOUR = "tab:blue"
IRL_COLOUR = "tab:orange"


##########################################################
# Automatically collect results when lists are empty
##########################################################
def runAgentsAndCollectResults():
    global QUERY_STEPS
    global QUERY_REWARDS
    global QUERY_CUMULATIVE_REWARDS
    global QUERY_HUMAN_QUERIES
    global QUERY_STATE_FEEDBACKS
    global QUERY_AUTONOMOUS_ACTIONS
    global IRL_STEPS
    global IRL_REWARDS
    global IRL_CUMULATIVE_REWARDS
    global IRL_ACTION_FEEDBACKS
    global IRL_STATE_FEEDBACKS
    global IRL_REJECTED_ACTIONS

    from query_based_agent import QueryBasedAgent
    from irl_agent_plus_15 import IRLAgentPlus

    print("Result lists are empty.")
    print("Both agents will now run for", PREFERRED_EPISODES, "episodes.")
    print("Please provide human feedback when each agent asks for it.")
    print("")

    query_agent = QueryBasedAgent()
    query_agent.play(PREFERRED_EPISODES)
    query_agent.cumulativeRewards()

    QUERY_STEPS = list(query_agent.numStates)
    QUERY_REWARDS = list(query_agent.rewards)
    QUERY_CUMULATIVE_REWARDS = list(query_agent.cumulativeReward[1:])
    QUERY_HUMAN_QUERIES = list(query_agent.queryCounts)
    # QueryBasedAgent asks for reached-state feedback once per step.
    QUERY_STATE_FEEDBACKS = list(query_agent.numStates)
    QUERY_AUTONOMOUS_ACTIONS = list(query_agent.autonomousCounts)

    irl_agent = IRLAgentPlus()
    irl_agent.play(PREFERRED_EPISODES)
    irl_agent.cumulativeRewards()

    IRL_STEPS = list(irl_agent.numStates)
    IRL_REWARDS = list(irl_agent.rewards)
    IRL_CUMULATIVE_REWARDS = list(irl_agent.cumulativeReward[1:])
    IRL_ACTION_FEEDBACKS = list(irl_agent.actionFeedbackCounts)
    IRL_STATE_FEEDBACKS = list(irl_agent.stateFeedbackCounts)
    IRL_REJECTED_ACTIONS = list(irl_agent.rejectedActionCounts)


##########################################################
# Check that the entered results can be compared
##########################################################
def validateResults():
    if len(QUERY_STEPS) == 0 or len(IRL_STEPS) == 0:
        runAgentsAndCollectResults()

    query_results = {
        "QUERY_STEPS": QUERY_STEPS,
        "QUERY_REWARDS": QUERY_REWARDS,
        "QUERY_CUMULATIVE_REWARDS": QUERY_CUMULATIVE_REWARDS,
        "QUERY_HUMAN_QUERIES": QUERY_HUMAN_QUERIES,
        "QUERY_STATE_FEEDBACKS": QUERY_STATE_FEEDBACKS,
        "QUERY_AUTONOMOUS_ACTIONS": QUERY_AUTONOMOUS_ACTIONS
    }
    irl_results = {
        "IRL_STEPS": IRL_STEPS,
        "IRL_REWARDS": IRL_REWARDS,
        "IRL_CUMULATIVE_REWARDS": IRL_CUMULATIVE_REWARDS,
        "IRL_ACTION_FEEDBACKS": IRL_ACTION_FEEDBACKS,
        "IRL_STATE_FEEDBACKS": IRL_STATE_FEEDBACKS,
        "IRL_REJECTED_ACTIONS": IRL_REJECTED_ACTIONS
    }

    query_episodes = len(QUERY_STEPS)
    irl_episodes = len(IRL_STEPS)

    if query_episodes != irl_episodes:
        print("ERROR: Both agents must have the same number of episodes.")
        print("Query-Based Agent episodes:", query_episodes)
        print("IRLAgentPlus episodes:", irl_episodes)
        raise SystemExit

    # The workshop agents store cumulative reward with an initial zero.
    # Remove that extra starting point when lists are copied directly.
    if (len(QUERY_CUMULATIVE_REWARDS) == query_episodes + 1 and
            QUERY_CUMULATIVE_REWARDS[0] == 0):
        del QUERY_CUMULATIVE_REWARDS[0]
    if (len(IRL_CUMULATIVE_REWARDS) == irl_episodes + 1 and
            IRL_CUMULATIVE_REWARDS[0] == 0):
        del IRL_CUMULATIVE_REWARDS[0]

    for name, values in query_results.items():
        if len(values) != query_episodes:
            print("ERROR:", name, "contains", len(values), "values.")
            print("Every Query-Based Agent list must contain",
                  query_episodes, "episode values.")
            raise SystemExit

    for name, values in irl_results.items():
        if len(values) != irl_episodes:
            print("ERROR:", name, "contains", len(values), "values.")
            print("Every IRLAgentPlus list must contain",
                  irl_episodes, "episode values.")
            raise SystemExit

    if query_episodes != PREFERRED_EPISODES:
        print("WARNING: The comparison uses", query_episodes, "episodes.")
        print("For the intended experiment, 15 episodes are recommended.")

    return query_episodes


##########################################################
# Plot helpers
##########################################################
def addComparisonPlot(axis, episodes, query_values, irl_values,
                      title, x_label, y_label):
    axis.fill_between(
        episodes, query_values, 0, alpha=0.2, color=QUERY_COLOUR
    )
    axis.plot(
        episodes, query_values, 'o-', color=QUERY_COLOUR,
        label="Query-Based Agent"
    )
    axis.fill_between(
        episodes, irl_values, 0, alpha=0.2, color=IRL_COLOUR
    )
    axis.plot(
        episodes, irl_values, 'o-', color=IRL_COLOUR,
        label="IRLAgentPlus"
    )
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend()
    axis.grid(True, alpha=0.3)


def saveComparisonPlot(episodes, query_values, irl_values,
                       title, x_label, y_label, filename):
    plt.figure()
    axis = plt.gca()
    addComparisonPlot(
        axis, episodes, query_values, irl_values,
        title, x_label, y_label
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(COMPARISON_FOLDER, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


##########################################################
# Final terminal comparison
##########################################################
def printSummary(query_total_interactions, irl_total_interactions):
    query_successes = QUERY_REWARDS.count(1)
    irl_successes = IRL_REWARDS.count(1)
    query_failures = QUERY_REWARDS.count(-1)
    irl_failures = IRL_REWARDS.count(-1)
    query_success_rate = 100 * query_successes / len(QUERY_REWARDS)
    irl_success_rate = 100 * irl_successes / len(IRL_REWARDS)
    query_average_steps = np.mean(QUERY_STEPS)
    irl_average_steps = np.mean(IRL_STEPS)
    query_average_reward = np.mean(QUERY_REWARDS)
    irl_average_reward = np.mean(IRL_REWARDS)
    query_total_guidance = sum(QUERY_HUMAN_QUERIES)
    irl_total_guidance = sum(IRL_ACTION_FEEDBACKS)
    query_total_state_feedbacks = sum(QUERY_STATE_FEEDBACKS)
    irl_total_state_feedbacks = sum(IRL_STATE_FEEDBACKS)
    query_total_human = sum(query_total_interactions)
    irl_total_human = sum(irl_total_interactions)
    irl_total_rejected = sum(IRL_REJECTED_ACTIONS)

    print("")
    print("FINAL COMPARISON SUMMARY")
    print("-" * 76)
    print("{:<39}{:>17}{:>20}".format(
        "Metric", "Query-Based", "IRLAgentPlus"
    ))
    print("{:<39}{:>17}{:>20}".format(
        "Success Count", query_successes, irl_successes
    ))
    print("{:<39}{:>17}{:>20}".format(
        "Failure Count", query_failures, irl_failures
    ))
    print("{:<39}{:>16.1f}%{:>19.1f}%".format(
        "Success Rate", query_success_rate, irl_success_rate
    ))
    print("{:<39}{:>17.2f}{:>20.2f}".format(
        "Average Steps", query_average_steps, irl_average_steps
    ))
    print("{:<39}{:>17.2f}{:>20.2f}".format(
        "Average Reward", query_average_reward, irl_average_reward
    ))
    print("{:<39}{:>17}{:>20}".format(
        "Total Human Queries/Action Feedbacks",
        query_total_guidance, irl_total_guidance
    ))
    print("{:<39}{:>17}{:>20}".format(
        "Total State Feedbacks",
        query_total_state_feedbacks, irl_total_state_feedbacks
    ))
    print("{:<39}{:>17}{:>20}".format(
        "Total Human Interactions", query_total_human, irl_total_human
    ))
    print("{:<39}{:>17}{:>20}".format(
        "Rejected Actions", "N/A", irl_total_rejected
    ))
    print("-" * 76)

    if query_successes > irl_successes:
        best_performance = "Query-Based Agent"
    elif irl_successes > query_successes:
        best_performance = "IRLAgentPlus"
    elif query_average_reward > irl_average_reward:
        best_performance = "Query-Based Agent"
    elif irl_average_reward > query_average_reward:
        best_performance = "IRLAgentPlus"
    else:
        best_performance = "Both agents performed equally"

    if query_total_human < irl_total_human:
        best_efficiency = "Query-Based Agent"
    elif irl_total_human < query_total_human:
        best_efficiency = "IRLAgentPlus"
    else:
        best_efficiency = "Both agents used equal human effort"

    similar_success = abs(query_successes - irl_successes) <= 1
    if similar_success and query_total_human < irl_total_human:
        interpretation = (
            "Query-Based Agent achieved comparable performance with "
            "lower human supervision."
        )
    elif (irl_successes > query_successes and
          irl_total_human > query_total_human):
        interpretation = (
            "IRLAgentPlus achieved strong performance but required "
            "continuous human supervision."
        )
    elif query_successes > irl_successes:
        interpretation = (
            "Query-Based Agent achieved the stronger task performance."
        )
    elif irl_successes > query_successes:
        interpretation = (
            "IRLAgentPlus achieved the stronger task performance."
        )
    else:
        interpretation = (
            "Both agents achieved similar performance and human-effort levels."
        )

    print("Best Performance:", best_performance)
    print("Best Human-Effort Efficiency:", best_efficiency)
    print("Overall Interpretation:", interpretation)


##########################################################
# Generate comparison graphs
##########################################################
def createComparisonGraphs():
    number_of_episodes = validateResults()
    os.makedirs(COMPARISON_FOLDER, exist_ok=True)
    episodes = np.arange(number_of_episodes)

    query_total_interactions = (
        np.array(QUERY_HUMAN_QUERIES) + np.array(QUERY_STATE_FEEDBACKS)
    )
    irl_total_interactions = (
        np.array(IRL_ACTION_FEEDBACKS) + np.array(IRL_STATE_FEEDBACKS)
    )

    saveComparisonPlot(
        episodes, QUERY_STEPS, IRL_STEPS,
        "Steps per Episode: Query-Based Agent vs IRLAgentPlus",
        "Episode number", "Number of steps",
        "comparison_steps_per_episode.png"
    )

    saveComparisonPlot(
        episodes, QUERY_REWARDS, IRL_REWARDS,
        "Reward per Episode: Query-Based Agent vs IRLAgentPlus",
        "Episode number", "Reward at end of episode",
        "comparison_reward_per_episode.png"
    )

    saveComparisonPlot(
        episodes, QUERY_CUMULATIVE_REWARDS, IRL_CUMULATIVE_REWARDS,
        "Cumulative Reward: Query-Based Agent vs IRLAgentPlus",
        "Episode number", "Total reward",
        "comparison_cumulative_reward.png"
    )

    saveComparisonPlot(
        episodes, QUERY_HUMAN_QUERIES, IRL_ACTION_FEEDBACKS,
        "Human Guidance Before Action: Query-Based Queries vs "
        "IRLAgentPlus Action Feedback",
        "Episode number", "Number of human inputs",
        "comparison_human_guidance_before_action.png"
    )

    saveComparisonPlot(
        episodes, QUERY_STATE_FEEDBACKS, IRL_STATE_FEEDBACKS,
        "State Feedbacks per Episode: Query-Based Agent vs IRLAgentPlus",
        "Episode number", "Number of state feedbacks",
        "comparison_state_feedbacks.png"
    )

    saveComparisonPlot(
        episodes, query_total_interactions, irl_total_interactions,
        "Total Human Interactions per Episode",
        "Episode number", "Total human interactions",
        "comparison_total_human_interactions.png"
    )

    plt.figure()
    plt.fill_between(
        episodes, IRL_REJECTED_ACTIONS, 0,
        alpha=0.2, color=IRL_COLOUR
    )
    plt.plot(
        episodes, IRL_REJECTED_ACTIONS, 'o-',
        color=IRL_COLOUR, label="IRLAgentPlus"
    )
    plt.title("Rejected Actions per Episode: IRLAgentPlus Only")
    plt.xlabel("Episode number")
    plt.ylabel("Number of rejected actions")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(COMPARISON_FOLDER, "irl_rejected_actions_only.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    summary_names = [
        "Success count",
        "Failure count",
        "Average steps",
        "Average reward",
        "Human interactions",
        "State feedbacks"
    ]
    query_summary = [
        QUERY_REWARDS.count(1),
        QUERY_REWARDS.count(-1),
        np.mean(QUERY_STEPS),
        np.mean(QUERY_REWARDS),
        sum(query_total_interactions),
        sum(QUERY_STATE_FEEDBACKS)
    ]
    irl_summary = [
        IRL_REWARDS.count(1),
        IRL_REWARDS.count(-1),
        np.mean(IRL_STEPS),
        np.mean(IRL_REWARDS),
        sum(irl_total_interactions),
        sum(IRL_STATE_FEEDBACKS)
    ]

    bar_positions = np.arange(len(summary_names))
    bar_width = 0.35
    plt.figure(figsize=(12, 7))
    plt.bar(
        bar_positions - bar_width / 2, query_summary, bar_width,
        label="Query-Based Agent", color=QUERY_COLOUR
    )
    plt.bar(
        bar_positions + bar_width / 2, irl_summary, bar_width,
        label="IRLAgentPlus", color=IRL_COLOUR
    )
    plt.title("Final Summary Metrics: Query-Based Agent vs IRLAgentPlus")
    plt.xlabel("Metric")
    plt.ylabel("Value")
    plt.xticks(bar_positions, summary_names, rotation=20, ha="right")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(COMPARISON_FOLDER, "summary_bar_chart.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    figure, axes = plt.subplots(3, 2, figsize=(16, 12))
    combined_plots = [
        (QUERY_STEPS, IRL_STEPS, "Steps per episode", "Number of steps"),
        (QUERY_REWARDS, IRL_REWARDS, "Reward per episode", "Reward"),
        (QUERY_CUMULATIVE_REWARDS, IRL_CUMULATIVE_REWARDS,
         "Cumulative reward", "Total reward"),
        (QUERY_HUMAN_QUERIES, IRL_ACTION_FEEDBACKS,
         "Human guidance before action", "Number of human inputs"),
        (QUERY_STATE_FEEDBACKS, IRL_STATE_FEEDBACKS,
         "State feedbacks", "Number of state feedbacks"),
        (query_total_interactions, irl_total_interactions,
         "Total human interactions", "Total human interactions")
    ]

    for axis, plot_values in zip(axes.flat, combined_plots):
        query_values, irl_values, title, y_label = plot_values
        addComparisonPlot(
            axis, episodes, query_values, irl_values,
            title, "Episode number", y_label
        )

    figure.suptitle(
        "Final Comparison: Query-Based Agent vs IRLAgentPlus",
        fontsize=16
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            COMPARISON_FOLDER, "final_combined_comparison_figure.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    printSummary(query_total_interactions, irl_total_interactions)
    print("")
    print("Graph outputs saved in folder:", COMPARISON_FOLDER)


##########################################################
# Main
##########################################################
if __name__ == "__main__":
    createComparisonGraphs()
