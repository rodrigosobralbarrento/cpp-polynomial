#include "poly.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace
{
constexpr size_t pairs_per_worker = 250000;
constexpr size_t max_workers = 8;
constexpr size_t max_dense_width = 524288;

struct PartialProduct
{
    std::vector<std::int64_t> dense;
    std::unordered_map<power, std::int64_t> sparse;
    bool allocation_failed = false;
};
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
    polynomial sum = *this;
    for (const auto &[exponent, coefficient] : other.terms)
    {
        sum.add_term(exponent, coefficient);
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
            product.terms[exponent + shift] = coefficient * scale;
        }
        return product;
    }

    static const size_t available_workers = std::max(1u, std::thread::hardware_concurrency());
    const size_t pair_rows_per_worker = 1 + (pairs_per_worker - 1) / inner_terms.size();
    size_t worker_count = std::max(size_t{1}, outer_terms.size() / pair_rows_per_worker);
    worker_count = std::min(worker_count, std::min(available_workers, max_workers));

    using Term = std::pair<power, std::int64_t>;
    const std::vector<Term> outer(outer_terms.begin(), outer_terms.end());
    const std::vector<Term> inner(inner_terms.begin(), inner_terms.end());

    const power outer_max = outer.front().first;
    const power inner_max = inner.front().first;
    const power first_power = outer.back().first + inner.back().first;
    size_t dense_width = 0;
    if (outer_max <= std::numeric_limits<power>::max() - inner_max)
    {
        const power span = outer_max + inner_max - first_power;
        if (span < max_dense_width && span / 8 < outer.size() + inner.size() &&
            span / outer.size() < inner.size())
        {
            dense_width = span + 1;
        }
    }

    std::vector<PartialProduct> partials(worker_count);
    if (dense_width != 0)
    {
        for (auto &partial : partials)
        {
            partial.dense.resize(dense_width);
        }
    }

    const auto multiply_range = [&outer, &inner, first_power, dense_width](
        size_t begin, size_t end, PartialProduct &partial)
    {
        if (dense_width != 0)
        {
            for (size_t i = begin; i < end; ++i)
            {
                const auto &[left_power, left_coeff] = outer[i];
                for (const auto &[right_power, right_coeff] : inner)
                {
                    partial.dense[left_power + right_power - first_power] += left_coeff * right_coeff;
                }
            }
        }
        else
        {
            try
            {
                for (size_t i = begin; i < end; ++i)
                {
                    const auto &[left_power, left_coeff] = outer[i];
                    for (const auto &[right_power, right_coeff] : inner)
                    {
                        partial.sparse[left_power + right_power] += left_coeff * right_coeff;
                    }
                }
            }
            catch (const std::bad_alloc &)
            {
                partial.allocation_failed = true;
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(worker_count - 1);
    const size_t chunk_size = outer.size() / worker_count;
    const size_t extra_terms = outer.size() % worker_count;
    const size_t first_end = chunk_size + (extra_terms != 0);
    size_t begin = first_end;
    try
    {
        for (size_t i = 1; i < worker_count; ++i)
        {
            const size_t end = begin + chunk_size + (i < extra_terms);
            workers.push_back(std::thread(multiply_range, begin, end, std::ref(partials[i])));
            begin = end;
        }
    }
    catch (...)
    {
        for (auto &worker : workers)
        {
            worker.join();
        }
        throw;
    }

    multiply_range(0, first_end, partials.front());
    for (auto &worker : workers)
    {
        worker.join();
    }

    if (dense_width != 0)
    {
        auto &coefficients = partials.front().dense;
        for (size_t i = 1; i < partials.size(); ++i)
        {
            for (size_t j = 0; j < dense_width; ++j)
            {
                coefficients[j] += partials[i].dense[j];
            }
        }
        for (size_t i = dense_width; i > 0; --i)
        {
            if (coefficients[i - 1] != 0)
            {
                product.terms[first_power + (i - 1)] = coefficients[i - 1];
            }
        }
    }
    else
    {
        for (const auto &partial : partials)
        {
            if (partial.allocation_failed)
            {
                throw std::bad_alloc();
            }
        }
        auto &coefficients = partials.front().sparse;
        for (size_t i = 1; i < partials.size(); ++i)
        {
            for (const auto &[exponent, coefficient] : partials[i].sparse)
            {
                coefficients[exponent] += coefficient;
            }
        }
        for (const auto &[exponent, coefficient] : coefficients)
        {
            if (coefficient != 0)
            {
                product.terms[exponent] = coefficient;
            }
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
    auto tail = divisor.terms.begin();
    ++tail;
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
