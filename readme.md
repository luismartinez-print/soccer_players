# Machine Learning for Soccer
Luis Martinez

## Source of the Data

The data was extracted from Kaggle here is the link to the data
respository:
https://www.kaggle.com/datasets/shushrutsharma/top-5-football-leagues?select=FullShotsData.csv

## Objective

Utilize unsupervised learning algorithms to describe players shooting.

This analysis can be used to find suitable players for specific needs of
a team.

## Overview of the Data

### Summary Stats and Feature Selection

Here we can observe the first rows of the data frame, as we can see we
have a one action per row data.

This means that each time a player makes a shot some statistics are
recorded.

Some key features that are worth mentioning are: -Player Name -Position
(X, Y) -Result of the shot -Shot Type -Situation -Expected Goal -Last
Action before the shot -Some contextual data (date, time, away team,
home team, result)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | id | minute | result | X | Y | xG | player | h_a | player_id | situation | year | shotType | match_id | h_team | a_team | h_goals | a_goals | date | player_assisted | lastAction |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 378451.0 | 20 | BlockedShot | 0.876 | 0.602 | 0.019479 | Ollie Watkins | h | 8865 | OpenPlay | 2020 | Head | 14104 | Aston Villa | Sheffield United | 1 | 0 | 2020-09-21 17:00:00 | Matthew Cash | Aerial |
| 1 | 378458.0 | 54 | MissedShots | 0.878 | 0.430 | 0.031428 | Ollie Watkins | h | 8865 | OpenPlay | 2020 | Head | 14104 | Aston Villa | Sheffield United | 1 | 0 | 2020-09-21 17:00:00 | Trézéguet | Cross |
| 2 | 378464.0 | 77 | MissedShots | 0.858 | 0.679 | 0.060696 | Ollie Watkins | h | 8865 | OpenPlay | 2020 | RightFoot | 14104 | Aston Villa | Sheffield United | 1 | 0 | 2020-09-21 17:00:00 | John McGinn | Pass |
| 3 | 379954.0 | 34 | MissedShots | 0.831 | 0.655 | 0.127710 | Ollie Watkins | a | 8865 | OpenPlay | 2020 | RightFoot | 14114 | Fulham | Aston Villa | 0 | 3 | 2020-09-28 17:00:00 | Jack Grealish | TakeOn |
| 4 | 379956.0 | 46 | MissedShots | 0.943 | 0.500 | 0.445354 | Ollie Watkins | a | 8865 | FromCorner | 2020 | Head | 14114 | Fulham | Aston Villa | 0 | 3 | 2020-09-28 17:00:00 | Conor Hourihane | Cross |

</div>

Lets analyze some summary statistics about the whole data and see what
we can observe.

From this information we can see that the most frequent player in the
data is Cristiano Ronaldo. Cristiano takes 1,204 shots in this data set.

We can also take that most of the shots are missed and the mean distance
from these shots.

If we observe the X data the mean is 0.84, this means that it is approx
0.16 units away and 0.5 in y in width. The mean position is the center
is 0.16 units away and just in the center.

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | id | minute | result | X | Y | xG | player | h_a | player_id | situation | year | shotType | match_id | h_team | a_team | h_goals | a_goals | date | player_assisted | lastAction |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| count | 292070.000000 | 292070.000000 | 292070 | 292070.000000 | 292070.000000 | 292070.000000 | 292070 | 292070 | 292070.000000 | 292070 | 292070.000000 | 292070 | 292070.000000 | 292070 | 292070 | 292070.000000 | 292070.000000 | 292070 | 214398 | 258276 |
| unique | NaN | NaN | 6 | NaN | NaN | NaN | 5033 | 2 | NaN | 5 | NaN | 4 | NaN | 174 | 174 | NaN | NaN | 6782 | 5445 | 40 |
| top | NaN | NaN | MissedShots | NaN | NaN | NaN | Cristiano Ronaldo | h | NaN | OpenPlay | NaN | RightFoot | NaN | Napoli | Roma | NaN | NaN | 2019-05-12 14:00:00 | Dimitri Payet | Pass |
| freq | NaN | NaN | 114529 | NaN | NaN | NaN | 1204 | 160989 | NaN | 213467 | NaN | 150477 | NaN | 3435 | 3274 | NaN | NaN | 379 | 659 | 103522 |
| mean | 180836.924624 | 48.571801 | NaN | 0.843213 | 0.504781 | 0.107968 | NaN | NaN | 2525.749314 | NaN | 2016.653302 | NaN | 7044.213350 | NaN | NaN | 1.591800 | 1.245801 | NaN | NaN | NaN |
| std | 115471.138400 | 26.582925 | NaN | 0.089319 | 0.130116 | 0.160665 | NaN | NaN | 2116.636754 | NaN | 1.814234 | NaN | 4245.805379 | NaN | NaN | 1.334063 | 1.190026 | NaN | NaN | NaN |
| min | 1.000000 | 0.000000 | NaN | 0.003000 | 0.000000 | 0.000000 | NaN | NaN | 2.000000 | NaN | 2014.000000 | NaN | 81.000000 | NaN | NaN | 0.000000 | 0.000000 | NaN | NaN | NaN |
| 25% | 83240.250000 | 26.000000 | NaN | 0.779000 | 0.413000 | 0.023763 | NaN | NaN | 813.000000 | NaN | 2015.000000 | NaN | 3520.000000 | NaN | NaN | 1.000000 | 0.000000 | NaN | NaN | NaN |
| 50% | 164120.500000 | 49.000000 | NaN | 0.862000 | 0.502000 | 0.049402 | NaN | NaN | 1884.000000 | NaN | 2017.000000 | NaN | 7341.000000 | NaN | NaN | 1.000000 | 1.000000 | NaN | NaN | NaN |
| 75% | 283388.750000 | 71.000000 | NaN | 0.908000 | 0.598000 | 0.093748 | NaN | NaN | 3553.000000 | NaN | 2018.000000 | NaN | 10438.000000 | NaN | NaN | 2.000000 | 2.000000 | NaN | NaN | NaN |
| max | 391215.000000 | 103.000000 | NaN | 0.999000 | 0.997000 | 0.979887 | NaN | NaN | 9161.000000 | NaN | 2020.000000 | NaN | 15885.000000 | NaN | NaN | 10.000000 | 9.000000 | NaN | NaN | NaN |

</div>

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 292070 entries, 0 to 292069
    Data columns (total 20 columns):
     #   Column           Non-Null Count   Dtype  
    ---  ------           --------------   -----  
     0   id               292070 non-null  float64
     1   minute           292070 non-null  int64  
     2   result           292070 non-null  object 
     3   X                292070 non-null  float64
     4   Y                292070 non-null  float64
     5   xG               292070 non-null  float64
     6   player           292070 non-null  object 
     7   h_a              292070 non-null  object 
     8   player_id        292070 non-null  int64  
     9   situation        292070 non-null  object 
     10  year             292070 non-null  int64  
     11  shotType         292070 non-null  object 
     12  match_id         292070 non-null  int64  
     13  h_team           292070 non-null  object 
     14  a_team           292070 non-null  object 
     15  h_goals          292070 non-null  int64  
     16  a_goals          292070 non-null  int64  
     17  date             292070 non-null  object 
     18  player_assisted  214398 non-null  object 
     19  lastAction       258276 non-null  object 
    dtypes: float64(4), int64(6), object(10)
    memory usage: 44.6+ MB

Let’s focus on some import features that we care more than others for
the analysis.

``` python
df = df[['minute', 'result', 'X', 'Y', 'xG', 'player', 'shotType', 'lastAction']]
df.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | minute | result      | X     | Y     | xG       | player        | shotType  | lastAction |
|-----|--------|-------------|-------|-------|----------|---------------|-----------|------------|
| 0   | 20     | BlockedShot | 0.876 | 0.602 | 0.019479 | Ollie Watkins | Head      | Aerial     |
| 1   | 54     | MissedShots | 0.878 | 0.430 | 0.031428 | Ollie Watkins | Head      | Cross      |
| 2   | 77     | MissedShots | 0.858 | 0.679 | 0.060696 | Ollie Watkins | RightFoot | Pass       |
| 3   | 34     | MissedShots | 0.831 | 0.655 | 0.127710 | Ollie Watkins | RightFoot | TakeOn     |
| 4   | 46     | MissedShots | 0.943 | 0.500 | 0.445354 | Ollie Watkins | Head      | Cross      |

</div>

Lets see how many unique players we have in the data set.

``` python
len(df['player'].unique())
```

    5033

Before doing some aggregation, lets explore some graphical images about
how our data looks like.

What is the distribution of the expected goal of each shot.

``` python
plot_1 = (
    ggplot(data=df, mapping = aes(x = 'xG'))
    + geom_density(fill = 'green', alpha = 0.3)
    + theme(
        panel_grid_major=element_blank(), # Turn of the background grid
        panel_grid_minor=element_blank(),
        panel_border=element_blank(),
        panel_background=element_blank()
        )
    + labs(
        x = "Expected Goal Value (Prob of Goal)",
        title = "Distribution of Prob of Goal per Shot")
)
plot_1.save(filename = 'xg_density_plot.png', width = 6, height=4)
```

    C:\Users\luism\Coding\REV-M\rev-m\Lib\site-packages\plotnine\ggplot.py:623: PlotnineWarning: Saving 6 x 4 in image.
    C:\Users\luism\Coding\REV-M\rev-m\Lib\site-packages\plotnine\ggplot.py:624: PlotnineWarning: Filename: xg_density_plot.png

![Distribution of Expected Goals](xg_density_plot.png) It is obvious
that the majority of the shots taken have less than 0.25 chance of being
a goal. However, we can see that there is a slight bump in the 0.75
range.

What are the best players with best xGoal?

``` python
best_xgoal = df.groupby('player')['xG'].mean().reset_index()
best_xgoal.sort_values(by = 'xG', ascending = False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|      | player            | xG       |
|------|-------------------|----------|
| 2883 | Lucas Ribeiro     | 0.622933 |
| 1122 | Denys Oliinyk     | 0.621605 |
| 4976 | Zoumana Camara    | 0.596918 |
| 541  | Bartosz Bialek    | 0.581985 |
| 2461 | Juan Soriano      | 0.570147 |
| ...  | ...               | ...      |
| 3375 | Michele Cremonesi | 0.006812 |
| 534  | Baptiste Reynet   | 0.006314 |
| 1532 | Florian Kohls     | 0.006044 |
| 3565 | Nelson Sissoko    | 0.005563 |
| 3299 | Maxime Baca       | 0.005132 |

<p>5033 rows × 2 columns</p>
</div>

This data is interesting, we have some players that are not who we
thought.

But this begs the question how many shots did they took ? Lets group all
the data by player.

First we need to dummy code the columns to see the categorical as 1s and
0s

``` python
df = pd.get_dummies(df, columns=['result', 'shotType', 'lastAction'], dtype = int)
```

Now we can aggregate the information by player, but only information
that would really help us.

We want to know things that are associated as goals and some of the last
action.

Lets prepare the aggregation.

``` python
agg_dict = {
    'minute': 'mean',
    'X': 'mean',
    'Y': 'mean',
    'xG': 'mean'
    }

#lets cherry pick some columns

cols = df.columns.to_list()
keeper = [bool(re.search(r'result|GoodSkill|Throughball|Pass|BallTouch', col)) for col in cols]
keeper_col = df.columns[keeper]
for col in keeper_col:
    agg_dict[col] = 'sum'
players = df.groupby('player').agg(agg_dict).reset_index()
players
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | player | minute | X | Y | xG | result_BlockedShot | result_Goal | result_MissedShots | result_OwnGoal | result_SavedShot | result_ShotOnPost | lastAction_BallTouch | lastAction_BlockedPass | lastAction_GoodSkill | lastAction_HeadPass | lastAction_OffsidePass | lastAction_Pass | lastAction_Throughball |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Aaron Connolly | 47.666667 | 0.873822 | 0.518733 | 0.135702 | 16 | 4 | 14 | 0 | 11 | 0 | 1 | 0 | 0 | 0 | 1 | 16 | 2 |
| 1 | Aaron Cresswell | 46.553571 | 0.794786 | 0.608188 | 0.047428 | 29 | 8 | 47 | 0 | 23 | 5 | 1 | 0 | 0 | 3 | 0 | 38 | 0 |
| 2 | Aaron Hickey | 60.000000 | 0.730000 | 0.574000 | 0.018135 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| 3 | Aaron Hunt | 48.282051 | 0.820256 | 0.478936 | 0.108997 | 26 | 10 | 19 | 1 | 20 | 2 | 0 | 0 | 0 | 3 | 0 | 31 | 2 |
| 4 | Aaron Lennon | 45.392157 | 0.853980 | 0.476196 | 0.104469 | 14 | 8 | 14 | 0 | 15 | 0 | 0 | 0 | 1 | 3 | 0 | 15 | 0 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 5028 | Óscar Rodríguez | 45.000000 | 0.795969 | 0.537732 | 0.071000 | 24 | 13 | 51 | 0 | 37 | 2 | 2 | 0 | 0 | 10 | 0 | 51 | 0 |
| 5029 | Óscar Romero | 57.468750 | 0.787375 | 0.382656 | 0.032965 | 9 | 0 | 10 | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| 5030 | Óscar Trejo | 47.386555 | 0.833933 | 0.518866 | 0.093286 | 41 | 11 | 42 | 0 | 23 | 2 | 2 | 1 | 0 | 2 | 0 | 44 | 1 |
| 5031 | Ömer Toprak | 47.307692 | 0.874788 | 0.516596 | 0.089682 | 6 | 3 | 27 | 1 | 14 | 1 | 1 | 0 | 0 | 0 | 0 | 3 | 0 |
| 5032 | Özkan Yildirim | 80.000000 | 0.936000 | 0.334000 | 0.083136 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |

<p>5033 rows × 18 columns</p>
</div>

### Top Scorers and Player Stats

We can now see our top scorers in our data set

``` python
players.sort_values(by='result_Goal', ascending=False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | player | minute | X | Y | xG | result_BlockedShot | result_Goal | result_MissedShots | result_OwnGoal | result_SavedShot | result_ShotOnPost | lastAction_BallTouch | lastAction_BlockedPass | lastAction_GoodSkill | lastAction_HeadPass | lastAction_OffsidePass | lastAction_Pass | lastAction_Throughball |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 2792 | Lionel Messi | 50.057377 | 0.841320 | 0.496812 | 0.156951 | 272 | 205 | 272 | 0 | 309 | 40 | 3 | 1 | 0 | 6 | 0 | 419 | 29 |
| 916 | Cristiano Ronaldo | 46.667774 | 0.855665 | 0.528782 | 0.154374 | 275 | 194 | 405 | 0 | 297 | 33 | 10 | 0 | 0 | 9 | 1 | 488 | 32 |
| 4051 | Robert Lewandowski | 47.228132 | 0.887291 | 0.508980 | 0.209244 | 180 | 174 | 286 | 0 | 183 | 23 | 7 | 1 | 2 | 23 | 0 | 252 | 29 |
| 2910 | Luis Suárez | 48.235641 | 0.881797 | 0.500549 | 0.209680 | 114 | 154 | 208 | 0 | 175 | 28 | 2 | 0 | 0 | 15 | 0 | 269 | 60 |
| 1851 | Harry Kane | 46.648990 | 0.853015 | 0.505806 | 0.155483 | 189 | 148 | 229 | 2 | 205 | 19 | 5 | 1 | 0 | 7 | 0 | 317 | 27 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 3288 | Max Christiansen | 55.523810 | 0.781333 | 0.456810 | 0.026694 | 7 | 0 | 10 | 0 | 4 | 0 | 1 | 0 | 0 | 1 | 0 | 10 | 0 |
| 3287 | Max Besuschkow | 4.000000 | 0.720000 | 0.624000 | 0.043390 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3286 | Max Aarons | 63.357143 | 0.876571 | 0.312214 | 0.046491 | 6 | 0 | 4 | 0 | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 9 | 0 |
| 3282 | Mauro Burruchaga | 62.000000 | 0.697000 | 0.723000 | 0.010065 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| 3280 | Maurizio Domizzi | 55.000000 | 0.904667 | 0.448000 | 0.065611 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

<p>5033 rows × 18 columns</p>
</div>

Now these players are more known, since now we are focusing in top
goals. These stats span from the season 2014/2015 to 2019/2020.

## Applying Unsupervised Learning

### Preparing Data and Exploring K-Means

Lets know cluster our players using K-means clustering. This will allow
us to identify different types of players that we have when it comes to
shots and scoring.

Let’s import from the scikit learn library for machine learning.

``` python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples, silhouette_score
```

So let’s demostrate how this works.

Let’s first just vizualise a two relationship status; for example goals
and xGoal (Prob of goal).

But first we must understand that our statistics are on different scales
so we have to scale them. This works because now look at them as mean 0
and standard deviation 1. With this we can separate them by their value
in standard deviations and not in raw values. This will keep out players
who have very high prob of goal per shot (one shot) to appear as great
scorers, since they will likely have very low goals.

``` python
scaler = StandardScaler(with_mean=True, with_std=True)
players_name = players['player'].astype(str)
X = players.drop('player', axis = 1)
X_scaled = scaler.fit_transform(X.values)
X_scaled
```

    array([[-0.34251522,  0.65051422,  0.22017422, ...,  8.35986387,
            -0.12515446,  0.22997228],
           [-0.42677246, -0.71658087,  1.45541663, ..., -0.11961917,
             0.47751811, -0.32783519],
           [ 0.59107306, -1.83717971,  0.98333318, ..., -0.11961917,
            -0.53606758, -0.32783519],
           ...,
           [-0.36371868, -0.03945383,  0.22199988, ..., -0.11961917,
             0.64188336, -0.04893145],
           [-0.36968826,  0.66722724,  0.19066262, ..., -0.11961917,
            -0.48127917, -0.32783519],
           [ 2.10499999,  1.72600332, -2.33074591, ..., -0.11961917,
            -0.53606758, -0.32783519]], shape=(5033, 17))

Now that we have scaled data we can vizualise for exmaple a bivariate
relationship (for now)

``` python
X_scaled_df = pd.DataFrame(
    data = X_scaled,
    columns= X.columns,
    index = X.index
)

scaled_players_df = pd.concat([players_name, X_scaled_df], axis = 1)

plot_2 = (
    ggplot(data = scaled_players_df, mapping = aes(x = 'result_Goal', y = 'xG'))
    + geom_point()
    + theme(
    panel_grid_major=element_blank(), 
    panel_grid_minor=element_blank(),
    panel_border=element_blank(),
    panel_background=element_blank()
    )
    + labs(
        x = 'Goals',
        y = 'Goal Probability',
        title = 'Goals vs Mean Goal Probability per Shot',
    )

)
plot_2.save(filename='plot_2.png', width=8, height = 8)
```

    C:\Users\luism\Coding\REV-M\rev-m\Lib\site-packages\plotnine\ggplot.py:623: PlotnineWarning: Saving 8 x 8 in image.
    C:\Users\luism\Coding\REV-M\rev-m\Lib\site-packages\plotnine\ggplot.py:624: PlotnineWarning: Filename: plot_2.png

![Player Scatterplot for Goals and mean Goal Probability](plot_2.png)

In this first relationship we can see that the majority of players are
on the left side with very few goals but high goal probability, this
because of shooting only when close.

But we do have a group of players that score an enourmous amount, very
far in standard deviations we can group them.

### First Cluster

Lets do a first cluster with KMeans and just try a number of clusters,
then we will optimize this hyperparameter.

``` python
kmeans1 = KMeans(
    n_clusters= 5,
    n_init=25,
    max_iter= 100,
    random_state= 123,
    algorithm='lloyd'
).fit(X_scaled)
```

Lets Merge it to our player Data

``` python
players['cluster'] = kmeans1.labels_
cluster_sizes = players["cluster"].value_counts().sort_index()
cluster_sizes
```

    cluster
    0    2132
    1    1983
    2     114
    3     741
    4      63
    Name: count, dtype: int64

We now can see how our algorithm has placed our players in groups.

We can now visualize the data per player and keep a sense of how they
are grouped.

``` python
players_by_cluster = players[['player', 'cluster', 'result_Goal']].sort_values(["result_Goal", "cluster"])

players_by_cluster
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|      | player             | cluster | result_Goal |
|------|--------------------|---------|-------------|
| 2    | Aaron Hickey       | 0       | 0           |
| 10   | Aarón Martín       | 0       | 0           |
| 11   | Aarón Ñíguez       | 0       | 0           |
| 12   | Abdallah Ndour     | 0       | 0           |
| 19   | Abdou Traoré       | 0       | 0           |
| ...  | ...                | ...     | ...         |
| 1851 | Harry Kane         | 2       | 148         |
| 2910 | Luis Suárez        | 2       | 154         |
| 4051 | Robert Lewandowski | 2       | 174         |
| 916  | Cristiano Ronaldo  | 2       | 194         |
| 2792 | Lionel Messi       | 2       | 205         |

<p>5033 rows × 3 columns</p>
</div>

We can clearly see that at the very top we have some players that may be
unknown and at the bottom our best performers are grouped together.

### Visualizing the First Cluster

We can now vizualise what makes each cluster unique and different.

Preparing the data for easy plotting and seeing a heat map of the
features

``` python
from pandas.api.types import CategoricalDtype
centers_df = (pd.DataFrame(kmeans1.cluster_centers_, columns = X.columns).assign(cluster = np.arange(0,5)).loc[:, ['cluster'] + X.columns.to_list()])

center_long = (centers_df.melt(id_vars = ['cluster'], var_name = "features", value_name='values').copy())

sorted_features = sorted([c for c in centers_df.columns if c != 'cluster'])

center_long['features'] = center_long['features'].astype(CategoricalDtype(categories = sorted_features, ordered = True))
```

``` python
heat_1 = (
    ggplot(data = center_long, mapping = aes(x = 'features', y = 'cluster', fill = 'values'))
    + scale_y_continuous(breaks = list(range(0,5)))
    + geom_tile()
    + theme_bw()
    + scale_fill_gradient2(
        low='blue', mid = 'white', high='green',
        midpoint= 0, na_value= 'grey'
    )
    + theme(                                             # Modify plot elements
        panel_grid_major=element_blank(),
        panel_grid_minor=element_blank(),
        panel_border=element_blank(),
        panel_background=element_blank()
    )
    + labs(
        x = 'Features',
        y = 'Cluster',
        title = 'Cluster Centers (scaled)',
        subtitle= 'Blue below avg, red above avg'
    )
    + coord_flip()
)
heat_1.save(filename='heat_map_1.png', width=8, height= 8)
```

    C:\Users\luism\Coding\REV-M\rev-m\Lib\site-packages\plotnine\ggplot.py:623: PlotnineWarning: Saving 8 x 8 in image.
    C:\Users\luism\Coding\REV-M\rev-m\Lib\site-packages\plotnine\ggplot.py:624: PlotnineWarning: Filename: heat_map_1.png

![Heat Map of Feature Strenght per Cluster](heat_map_1.png)
