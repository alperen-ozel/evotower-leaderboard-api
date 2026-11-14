# Leaderboard ranking

## Best score or latest score

The leaderboard shows the best score of each player, not the latest one.
If a player submits a lower score later, the best score and the rank do not change.
Each player appears only once on the leaderboard, even if they submitted many scores.

## How ties are ranked

When two players have the same best score, the player who reached that score first ranks higher.
Because of this tie-break, every player has a unique rank. Two players never share the same rank.

The time used for the tie-break is the earliest time the player reached their best score.

## Rank of a player

Rank 1 is the highest. The rank of a player is 1 plus the number of players who are ahead of them.
A player is ahead with a higher best score, or with the same best score reached earlier.

## Size of the leaderboard

`GET /leaderboard` returns the top players. The `top` query parameter sets how many, from 1 to 100.
The default is 10. A value below 1 or above 100 is rejected with status 422.
If `top` is larger than the number of players, all players are returned.
Each entry has a `rank`, a `player_name` and a `score`.
