"""Programmer: Tom White
Course: CPSC 322, PA #3
Date: 2026-10-15
Description: labeled matplot lib plots
"""

import matplotlib.pyplot as plt
from mysklearn import myutils as ut
from mysklearn.mypytable import MyPyTable

def frequency_diagram(labels, frequencies, title, xlabel,ylabel):
    """Display a basic bar chart showing the count for each category

    Args:
        labels (list): Ordered category labels
        frequencies (list of int): Count for each category
        title (str): Chart title.
        xlabel (str): Description of the categories.
    """
    plt.figure(figsize=(9, 4.5))
    positions = range(len(labels))
    plt.bar(positions, frequencies)
    plt.xticks(positions, labels, rotation=35)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def histogram(values, title, xlabel,ylabel ):
    """Display a histogram with matplotlib's default of ten equal-width bins.

    Args:
        values (list of float): Numeric observations.
        title (str): Chart title.
        xlabel (str): Attribute name and units.
    """
    plt.figure(figsize=(7, 4.5))
    plt.hist(values, color="steelblue", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()


def scatter_plot(x_values, y_values, title, xlabel, ylabel):
    """Display paired numeric observations as a scatter plot.

    Args:
        x_values (list of float): Horizontal coordinates.
        y_values (list of float): Matching vertical coordinates.
        title (str): Chart title.
        xlabel (str): Horizontal attribute name and units.
        ylabel (str): Vertical attribute name and units.
    """
    plt.figure(figsize=(7, 4.5))
    plt.scatter(x_values, y_values, s=24, alpha=0.65, color="steelblue")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def grouped_box_plot(labels, groups, title, xlabel, ylabel):
    """Display vertical box plots using default 1.5-IQR whiskers.

    Args:
        labels (list): Labels in group order.
        groups (list of list of float): Numeric observations for each group.
        title (str): Chart title.
        xlabel (str): Grouping attribute name.
        ylabel (str): Numeric attribute name and units.
    """
    _, axis = plt.subplots(figsize=(10, 5))
    axis.boxplot(groups)
    axis.set_xticks(range(1, len(labels) + 1), [str(label) for label in labels])
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()

def group_by_plot_last_touch(rl_data):
    group_titles, groups = ut.group_by(rl_data.data,rl_data.column_names,"previous_touch")
    positions = ["center", None,None,None]
    # print(group_titles)
    colors = ["#ff00cc","#aadd22","#ffcc00","#00ccff"]
    subplots = [221,222,223,224]
    plt.rcParams['text.color'] = 'white'
    plt.rcParams['axes.labelcolor'] = 'white'  # axis labels
    plt.rcParams['xtick.color'] = 'white'     # x-axis ticks
    plt.rcParams['ytick.color'] = 'white'
    plt.figure(figsize=(20, 12),facecolor = "#37474f")    
    plt.axis('off')

    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.suptitle("Goal Distance vs Ball Speed For each group", fontsize = 20)
    for i in range(len(group_titles)-1):
        data = MyPyTable(rl_data.column_names,groups[i])
        ball_speed = data.get_column("ball_speed_after_recorded")
        goal_distance = data.get_column("goal_distance_uu")
        stats = data.compute_summary_statistics(["goal"])
        print(stats.get_column("avg"))
        plt.subplot(subplots[i])
        plt.title(f"Last touch: {group_titles[i]}, Shot Accuracy: {stats.get_column("avg")[0]:.2f}", fontsize=13)
        plt.xlim(0, 200)    
        plt.ylim(0, 11000) 
        plt.xticks(ticks = [i for i in range(0,200,10)])  
        plt.yticks(ticks = [i for i in range(0,11000,750)])
        # plt.grid("on")

        plt.scatter(ball_speed,goal_distance, color=colors[i],s=15)
        # line = 
        plt.plot
        plt.xlabel("Ball Speed")
        plt.ylabel("Goal Distance")
    
def group_by_z_bins(rl_data):

    cutoffs = ut.bin_cutoff(rl_data.get_column("contact_z_uu"),4)
    # print(cutoffs)
    cutoffs = [0,100,500,1000,2000]
    bins = ut.what_vals_inwhatbins(rl_data.get_column("contact_z_uu"), cutoffs)
    names = ut.bin_names(cutoffs)
    # print(len(bins))
    # print(len(cutoffs))
    positions = ["center", None,None,None]
    # print(group_titles)
    colors = ["#ff00cc","#aadd22","#ffcc00","#00ccff"]
    subplots = [221,222,223,224]
    plt.rcParams['text.color'] = 'white'
    plt.rcParams['axes.labelcolor'] = 'white'  # axis labels
    plt.rcParams['xtick.color'] = 'white'     # x-axis ticks
    plt.rcParams['ytick.color'] = 'white'
    plt.figure(figsize=(20, 12),facecolor = "#37474f")    
    plt.axis('off')

    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.suptitle("Goal Distance vs Ball Speed For each group", fontsize = 20)

    for i in range(len(cutoffs)-1):
        group_data = []
        for j in rl_data.data:
            if j[rl_data.column_names.index("contact_z_uu")] in bins[i]:
                group_data += [j]



        data = MyPyTable(rl_data.column_names,group_data)
        ball_speed = data.get_column("ball_speed_after_recorded")
        goal_distance = data.get_column("goal_distance_uu")
        stats = data.compute_summary_statistics(["goal"])
        plt.subplot(subplots[i])
        plt.title(f"Z Range: {names[i]}, Shot Accuracy: {stats.get_column("avg")[0]:.2f}", fontsize=13)
        plt.xlim(0, 200)    
        plt.ylim(0, 11000) 
        plt.xticks(ticks = [i for i in range(0,200,10)])  
        plt.yticks(ticks = [i for i in range(0,11000,750)])
        # plt.grid("on")

        plt.scatter(ball_speed,goal_distance, color=colors[i],s=15)
        # line = 
        plt.plot
        plt.xlabel("Ball Speed")
        plt.ylabel("Goal Distance")

def ball_speed_comparison_graph(rl_data):
    
    goal_yes_indices = [i for i in range(len(rl_data.data)) if rl_data.data[i][rl_data.column_names.index("goal")] == 1]
    rl_data_goal_yes = MyPyTable(column_names=rl_data.column_names, data = [rl_data.data[i] for i in range(len(rl_data.data)) if i in goal_yes_indices])
    rl_data_goal_no = MyPyTable(column_names=rl_data.column_names, data = [rl_data.data[i] for i in range(len(rl_data.data)) if i not in goal_yes_indices])
    ball_speed_after_yes = rl_data_goal_yes.get_column("ball_speed_after_recorded")
    ball_speed_after_no = rl_data_goal_no.get_column("ball_speed_after_recorded")
    cutoffs = ut.bin_cutoff(rl_data.get_column("ball_speed_after_recorded"),4)
    # cutoffs_no = ut.bin_cutoff(rl_data.get_column("ball_speed_after_recorded"),4)
    print(cutoffs)
    # cutoffs = [0,.2,.3,.5,4]
    # bins = ut.what_vals_inwhatbins(rl_data.get_column("ball_speed_after_recorded"), cutoffs)
    import numpy as np
    bins = np.linspace(
        min(rl_data.get_column("ball_speed_after_recorded")),
        max(rl_data.get_column("ball_speed_after_recorded")),
        30
    )

    # bins_no = ut.what_vals_inwhatbins(rl_data.get_column("ball_speed_after_recorded"), cutoffs_no)

    # print(len(bins))
    # print(len(cutoffs))
    positions = ["center", None,None,None]

    colors = ["#ff00cc","#aadd22","#ffcc00","#00ccff"]
    subplots = [i for i in range(331,331+len(rl_data.column_names))]
    plt.rcParams['text.color'] = 'white'
    plt.rcParams['axes.labelcolor'] = 'white'  # axis labels
    plt.rcParams['xtick.color'] = 'white'     # x-axis ticks
    plt.rcParams['ytick.color'] = 'white'
    plt.figure(figsize=(20, 12),facecolor = "#37474f")    
    # plt.axis('off')

    plt.suptitle("Histogram Plot for Ball Speed", fontsize = 20)



    # plt.xlim(0, 200)    
    # plt.ylim(0, 11000) 
    # plt.xticks(ticks = [i for i in range(0,200,10)])  
    # plt.yticks(ticks = [i for i in range(0,11000,750)])
    # plt.grid("on")

    plt.hist(ball_speed_after_no,bins=bins,color="#ff4444",label = "No Goal")
    plt.hist(ball_speed_after_yes,bins=bins,color="#44ff44",label = "Goal")
    plt.legend( fontsize=20,title="Shot Outcome", title_fontsize=28,labelcolor="Black")

    plt.show


def goal_angle_groups_graph(rl_data):
    cutoffs = ut.bin_cutoff(rl_data.get_column("goal_angle_rad"),4)
    # print(cutoffs)
    cutoffs = [0,.2,.3,.5,4]
    bins = ut.what_vals_inwhatbins(rl_data.get_column("goal_angle_rad"), cutoffs)
    names = ut.bin_names(cutoffs)
    # print(len(bins))
    # print(len(cutoffs))
    positions = ["center", None,None,None]
    # print(group_titles)
    colors = ["#ff00cc","#aadd22","#ffcc00","#00ccff"]
    subplots = [221,222,223,224]
    plt.rcParams['text.color'] = 'white'
    plt.rcParams['axes.labelcolor'] = 'white'  # axis labels
    plt.rcParams['xtick.color'] = 'white'     # x-axis ticks
    plt.rcParams['ytick.color'] = 'white'
    plt.figure(figsize=(20, 12),facecolor = "#37474f")    
    plt.axis('off')

    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.suptitle("Goal Distance vs Ball Speed For each group", fontsize = 20)

    for i in range(len(cutoffs)-1):
        group_data = []
        for j in rl_data.data:
            if j[rl_data.column_names.index("goal_angle_rad")] in bins[i]:
                group_data += [j]



        data = MyPyTable(rl_data.column_names,group_data)
        ball_speed = data.get_column("ball_speed_after_recorded")
        goal_distance = data.get_column("goal_distance_uu")
        stats = data.compute_summary_statistics(["goal"])
        plt.subplot(subplots[i])
        
        plt.title(f"Goal Angle Rad Range: {names[i]}, Shot Accuracy: {stats.get_column("avg")[0]:.2f}", fontsize=13)
        plt.xlim(0, 200)    
        plt.ylim(0, 11000) 
        plt.xticks(ticks = [i for i in range(0,200,10)])  
        plt.yticks(ticks = [i for i in range(0,11000,750)])
        # plt.grid("on")

        plt.scatter(ball_speed,goal_distance, color=colors[i],s=15)
        # line = 
        plt.plot
        plt.xlabel("Ball Speed")
        plt.ylabel("Goal Distance")

def box_plot_attributes(rl_data):

    subplots = [331,332,333,334,335,336,337,338,339]
    plt.rcParams['text.color'] = 'white'
    plt.rcParams['axes.labelcolor'] = 'white'  # axis labels
    plt.rcParams['xtick.color'] = 'white'     # x-axis ticks
    plt.rcParams['ytick.color'] = 'white'
    plt.figure(figsize=(20, 12),facecolor = "#37474f")    
    plt.axis('off')

    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.suptitle("Box Plot for Each Attribute", fontsize = 20)

    for i in range(len(subplots)):
        if i == 0 or i == 8 or i == 12:
            pass
        else:
            data = rl_data.get_column(rl_data.column_names[i])
            
            plt.subplot(subplots[i])
            
            plt.title(f"Attribute: {rl_data.column_names[i]}", fontsize=13)

            plt.boxplot(data)
            # line = 
            plt.plot