#include "poly.h"

#include <algorithm>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace
{
constexpr size_t pairs_per_worker = 250000;
constexpr size_t max_workers = 8;
constexpr size_t max_dense_width = 524288;

template <typename MultiplyChunk, typename MergeChunk>
auto multiply_in_chunks(size_t term_count, size_t worker_count,
                        MultiplyChunk multiply_chunk, MergeChunk merge_chunk)
{
    using PartialProduct = decltype(multiply_chunk(0, term_count));
    std::vector<std::future<PartialProduct>> pending;
    pending.reserve(worker_count - 1);

    const size_t chunk_size = term_count / worker_count;
    const size_t extras = term_count % worker_count;
    size_t begin = 0;
    for (size_t worker = 0; worker + 1 < worker_count; ++worker)
    {
        const size_t end = begin + chunk_size + (worker < extras);
        pending.push_back(std::async(std::launch::async, multiply_chunk, begin, end));
        begin = end;
    }

    auto result = multiply_chunk(begin, term_count);
    for (auto &partial : pending)
    {
        merge_chunk(result, partial.get());
    }
    return result;
}
}

polynomial::polynomial() = default;

polynomial::polynomial(const polynomial &other) = default;

polynomial &polynomial::operator=(const polynomial &other) = default;

void polynomial::add_term(power exponent, std::int64_t coefficient)
{
    if (coefficient == 0)
    {
        return;
    }

    auto term = terms.try_emplace(exponent, 0).first;
    term->second += coefficient;
    if (term->second == 0)
    {
        terms.erase(term);
    }
}

void polynomial::print() const
{
    bool first_term = true;
    for (const auto &[exponent, coefficient] : canonical_form())
    {
        if (!first_term)
        {
            std::cout << (coefficient < 0 ? " " : " + ");
        }
        std::cout << coefficient;
        if (exponent != 0)
        {
            std::cout << "x^" << exponent;
        }
        first_term = false;
    }
    std::cout << '\n';
}

polynomial polynomial::operator+(const polynomial &other) const
{
    polynomial sum;
    auto left = terms.begin();
    auto right = other.terms.begin();
    while (left != terms.end() && right != other.terms.end())
    {
        if (left->first > right->first)
        {
            sum.terms.emplace_hint(sum.terms.end(), *left++);
        }
        else if (right->first > left->first)
        {
            sum.terms.emplace_hint(sum.terms.end(), *right++);
        }
        else
        {
            const auto coefficient = left->second + right->second;
            if (coefficient != 0)
            {
                sum.terms.emplace_hint(sum.terms.end(), left->first, coefficient);
            }
            ++left;
            ++right;
        }
    }
    for (; left != terms.end(); ++left)
    {
        sum.terms.emplace_hint(sum.terms.end(), *left);
    }
    for (; right != other.terms.end(); ++right)
    {
        sum.terms.emplace_hint(sum.terms.end(), *right);
    }
    return sum;
}

polynomial polynomial::operator+(int value) const
{
    polynomial sum = *this;
    sum.add_term(0, value);
    return sum;
}

polynomial operator+(int value, const polynomial &poly)
{
    return poly + value;
}

polynomial polynomial::operator*(const polynomial &other) const
{
    polynomial product;
    if (terms.empty() || other.terms.empty())
    {
        return product;
    }

    const bool left_is_larger = terms.size() >= other.terms.size();
    const auto &outer_terms = left_is_larger ? terms : other.terms;
    const auto &inner_terms = left_is_larger ? other.terms : terms;
    if (inner_terms.size() == 1)
    {
        const auto &[shift, scale] = *inner_terms.begin();
        for (const auto &[exponent, coefficient] : outer_terms)
        {
            product.terms.emplace_hint(product.terms.end(), exponent + shift, coefficient * scale);
        }
        return product;
    }

    const double pair_count = static_cast<double>(outer_terms.size()) * inner_terms.size();
    static const size_t available_workers = std::max(1u, std::thread::hardware_concurrency());
    const size_t worker_limit = std::min({available_workers, max_workers, outer_terms.size()});
    const size_t worker_count = static_cast<size_t>(
        std::clamp(pair_count / pairs_per_worker, 1.0, static_cast<double>(worker_limit)));

    using Term = std::pair<power, std::int64_t>;
    const std::vector<Term> outer(outer_terms.begin(), outer_terms.end());
    const std::vector<Term> inner(inner_terms.begin(), inner_terms.end());

    const power outer_max = outer.front().first;
    const power inner_max = inner.front().first;
    if (outer_max <= std::numeric_limits<power>::max() - inner_max)
    {
        const power first_power = outer.back().first + inner.back().first;
        const power span = outer_max + inner_max - first_power;
        if (span < max_dense_width && span < pair_count &&
            span / 8 < outer.size() + inner.size())
        {
            const size_t width = span + 1;
            const auto multiply_chunk = [&](size_t begin, size_t end)
            {
                std::vector<std::int64_t> partial(width);
                for (size_t i = begin; i < end; ++i)
                {
                    const auto &[left_power, left_coeff] = outer[i];
                    for (const auto &[right_power, right_coeff] : inner)
                    {
                        partial[left_power + right_power - first_power] += left_coeff * right_coeff;
                    }
                }
                return partial;
            };
            const auto merge_chunk = [](auto &result, const auto &partial)
            {
                for (size_t i = 0; i < result.size(); ++i)
                {
                    result[i] += partial[i];
                }
            };

            const auto coefficients = multiply_in_chunks(outer.size(), worker_count,
                                                         multiply_chunk, merge_chunk);
            for (size_t i = width; i > 0; --i)
            {
                const auto coefficient = coefficients[i - 1];
                if (coefficient != 0)
                {
                    product.terms.emplace_hint(product.terms.end(), first_power + (i - 1), coefficient);
                }
            }
            return product;
        }
    }

    const auto multiply_chunk = [&](size_t begin, size_t end)
    {
        std::unordered_map<power, std::int64_t> partial;
        for (size_t i = begin; i < end; ++i)
        {
            const auto &[left_power, left_coeff] = outer[i];
            for (const auto &[right_power, right_coeff] : inner)
            {
                partial[left_power + right_power] += left_coeff * right_coeff;
            }
        }
        return partial;
    };
    const auto merge_chunk = [](auto &result, auto partial)
    {
        result.merge(partial);
        for (const auto &[exponent, coefficient] : partial)
        {
            result[exponent] += coefficient;
        }
    };

    const auto coefficients = multiply_in_chunks(outer.size(), worker_count,
                                                 multiply_chunk, merge_chunk);
    for (const auto &[exponent, coefficient] : coefficients)
    {
        if (coefficient != 0)
        {
            product.terms.emplace(exponent, coefficient);
        }
    }
    return product;
}

polynomial polynomial::operator*(int value) const
{
    polynomial product;
    if (value != 0)
    {
        for (const auto &[exponent, coefficient] : terms)
        {
            product.terms.emplace_hint(product.terms.end(), exponent, coefficient * value);
        }
    }
    return product;
}

polynomial operator*(int value, const polynomial &poly)
{
    return poly * value;
}

polynomial polynomial::operator%(const polynomial &divisor) const
{
    if (divisor.terms.empty())
    {
        throw std::domain_error("polynomial division by zero");
    }

    const auto &[divisor_power, divisor_coeff] = *divisor.terms.begin();
    if (divisor_power == 0)
    {
        if (divisor_coeff != 1 && divisor_coeff != -1)
        {
            for (const auto &[exponent, coefficient] : terms)
            {
                if (coefficient % divisor_coeff != 0)
                {
                    throw std::domain_error("polynomial division requires integral coefficients");
                }
            }
        }
        return polynomial{};
    }

    polynomial remainder = *this;
    const auto tail = std::next(divisor.terms.begin());
    while (!remainder.terms.empty() && remainder.terms.begin()->first >= divisor_power)
    {
        const auto [leading_power, leading_coeff] = *remainder.terms.begin();
        if (leading_coeff % divisor_coeff != 0)
        {
            throw std::domain_error("polynomial division requires integral coefficients");
        }

        const power shift = leading_power - divisor_power;
        const auto factor = leading_coeff / divisor_coeff;
        remainder.terms.erase(remainder.terms.begin());
        for (auto term = tail; term != divisor.terms.end(); ++term)
        {
            const auto &[exponent, coefficient] = *term;
            remainder.add_term(exponent + shift, -(factor * coefficient));
        }
    }
    return remainder;
}

size_t polynomial::find_degree_of()
{
    return terms.empty() ? 0 : terms.begin()->first;
}

std::vector<std::pair<power, coeff>> polynomial::canonical_form() const
{
    if (terms.empty())
    {
        return {{0, 0}};
    }

    std::vector<std::pair<power, coeff>> result;
    result.reserve(terms.size());
    for (const auto &[exponent, coefficient] : terms)
    {
        result.emplace_back(exponent, static_cast<coeff>(coefficient));
    }
    return result;
}
