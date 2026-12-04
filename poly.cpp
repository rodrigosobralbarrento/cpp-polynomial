#include "poly.h"

#include <iostream>
#include <stdexcept>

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
    for (const auto &[left_power, left_coeff] : terms)
    {
        for (const auto &[right_power, right_coeff] : other.terms)
        {
            product.add_term(left_power + right_power, left_coeff * right_coeff);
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

    polynomial remainder = *this;
    const auto &[divisor_power, divisor_coeff] = *divisor.terms.begin();
    while (!remainder.terms.empty() && remainder.terms.begin()->first >= divisor_power)
    {
        const auto [leading_power, leading_coeff] = *remainder.terms.begin();
        if (leading_coeff % divisor_coeff != 0)
        {
            throw std::domain_error("polynomial division requires integral coefficients");
        }

        const power shift = leading_power - divisor_power;
        const auto factor = leading_coeff / divisor_coeff;
        for (const auto &[exponent, coefficient] : divisor.terms)
        {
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
