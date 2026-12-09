module DistributionsForwardDiffExt

import Distributions: Binomial
using ForwardDiff: Dual

Binomial(n::Integer, p::Dual; check_args::Bool=true) = Binomial(n, p.value; check_args=check_args)

end
