# ADR 0001: Use Historical S&P 500 Constituents

Status: Proposed

Date: 2026-11-14

Context and Alternatives: The stock pool can use the current S&P 500 component stocks, or the component stocks at each historical point in time. The current list is easy to obtain, but looking back on today's list, the companies that later exited or delisted will be omitted, resulting in survivor bias. The historical list is closer to the range of stocks that can be selected at that time, but additional member changes and stock codes need to be sorted out.

Decision and Consequences: This project selects the constituent stocks at the historical time, and each forecast only includes the stocks that belong to the index at that time. The list takes fja05680/sp500 as the starting point, checks the change date in combination with the S&P announcement, and saves the version used. Subsequently report the number of constituent stocks, price coverage and missing data on a monthly basis. The financial data retains flags for missing values, and the forecast made for the company before exiting the index is still evaluated according to the original forecast horizon. This can reduce the survivorship bias and increase the workload of handling name change, mergers and acquisitions and delisting records.
