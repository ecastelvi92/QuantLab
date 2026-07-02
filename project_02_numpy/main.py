import numpy as np
import pandas as pd
import yfinance as yf



def load_portfolio(file_path):
    df = pd.read_csv(file_path)
    return df


def calculate_position_metrics(tickers, shares, purchase_prices, current_prices):
    market_value = shares * current_prices
    cost_basis = shares * purchase_prices
    profit_loss = market_value - cost_basis
    percent_return = (profit_loss / cost_basis) * 100
    return market_value, cost_basis, profit_loss, percent_return


def calculate_portfolio_totals(market_value, cost_basis, profit_loss):
    portfolio_value = market_value.sum()
    total_cost_basis = cost_basis.sum()
    total_profit_loss = profit_loss.sum()
    total_return = (total_profit_loss / total_cost_basis) * 100
    return portfolio_value, total_cost_basis, total_profit_loss, total_return


def calculate_weights(market_value, portfolio_value):
    weights = (market_value / portfolio_value) * 100
    return weights


def get_summary_stats(tickers, weights, percent_return):
    largest_index = weights.argmax()
    best_index = percent_return.argmax()
    worst_index = percent_return.argmin()
    return largest_index, best_index, worst_index


def calculate_portfolio_risk(weights, expected_returns, cov_matrix):
    portfolio_weights = np.asarray(weights, dtype=float) / 100
    expected_returns = np.asarray(expected_returns, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    expected_return = portfolio_weights @ expected_returns
    variance = portfolio_weights @ cov_matrix @ portfolio_weights
    volatility = np.sqrt(variance)
    return expected_return, variance, volatility


def display_results(tickers,
                    market_values,
                    cost_basis,
                    profit_loss,
                    percent_return,
                    weights,
                    portfolio_value,
                    total_cost_basis,
                    total_profit_loss,
                    total_return,
                    largest_index,
                    best_index,
                    worst_index,
                    portfolio_expected_return,
                    variance,
                    volatility):
    for i in range(len(tickers)):
        print(f'\n{tickers[i]}')
        print(f"Market Value  : ${market_values[i]:,.2f}")
        print(f"Cost Basis    : ${cost_basis[i]:,.2f}")
        print(f"Profit / Loss : ${profit_loss[i]:,.2f}")
        print(f"Return        : {percent_return[i]:,.2f}%")
        print(f"Weight        : {weights[i]:,.2f}%")

    print('\n' + '=' * 60)

    print(f'\nLargest Position')
    print(tickers[largest_index], f"{weights[largest_index]:.2f}%")

    print(f"\nBest Performer")
    print(tickers[best_index], f"{percent_return[best_index]:.2f}%")

    print(f"\nWorst Performer")
    print(tickers[worst_index], f"{percent_return[worst_index]:.2f}%")

    print('\n' + '=' * 60)

    print(f'Portfolio Value: ${portfolio_value:,.2f}')
    print(f'Total Cost Basis: ${total_cost_basis:,.2f}')
    print(f'Total P/L: ${total_profit_loss:,.2f}')
    print(f'Total Return: {total_return:,.2f}%')

    print(f"Expected Portfolio Return: {portfolio_expected_return:.2%}")
    print(f"Portfolio Variance: {variance:.4f}")
    print(f"Portfolio Volatility: {volatility:.2%}")


def main():
    portfolio = load_portfolio('sample.csv')
    tickers = portfolio['Symbol'].to_numpy()

    shares = portfolio['Quantity'].to_numpy(dtype=float)
    purchase_prices = portfolio['Purchase Price'].to_numpy(dtype=float)
    current_prices = portfolio['Last Price'].to_numpy(dtype=float)

    data = yf.download(tickers.tolist(),
                       start='2016-01-01',
                       end='2026-06-30',
                       auto_adjust=False)

    adj_close_prices = data['Adj Close']
    returns = adj_close_prices.pct_change().dropna()
    returns = returns[tickers]

    expected_returns = returns.mean().to_numpy() * 252
    cov_matrix = returns.cov().to_numpy() * 252

    market_values, cost_basis, profit_loss, percent_return = calculate_position_metrics(
        tickers,
        shares,
        purchase_prices,
        current_prices)

    portfolio_value, total_cost_basis, total_profit_loss, total_return = calculate_portfolio_totals(
        market_values,
        cost_basis, profit_loss
    )

    weights = calculate_weights(market_values, portfolio_value)

    largest_index, best_index, worst_index = get_summary_stats(tickers,
                                                               weights,
                                                               percent_return)

    portfolio_expected_returns, variance, volatility = calculate_portfolio_risk(
        weights,
        expected_returns,
        cov_matrix)

    display_results(
        tickers,
        market_values,
        cost_basis,
        profit_loss,
        percent_return,
        weights,
        portfolio_value,
        total_cost_basis,
        total_profit_loss,
        total_return,
        largest_index,
        best_index,
        worst_index,
        portfolio_expected_returns,
        variance,
        volatility

    )

    print('\n' + '=' * 60)


if __name__ == '__main__':
    main()
