! SciPy 1.15.3 special/_logsumexp.py real, unweighted finite-maximum branch.
! Existing SciPy BSD notices apply; native typed adapters are MIT contributions.
module sklearn_nb_normalization
 use sklearn_common,only:dp
 use sklearn_ieee_math,only:ieee_difference
 use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
 use,intrinsic::iso_c_binding,only:c_double
 implicit none
 private
 public::nb_logsumexp
 interface
   function nb_log1p(x)bind(C,name='log1p')result(value)
     import c_double
     real(c_double),value::x
     real(c_double)::value
   end function
 end interface
contains
 real(dp)function nb_logsumexp(x)result(value)
   ! Callers retain their explicit NaN/infinite-maximum normalization branches.
   real(dp),intent(in)::x(:)
   real(dp)::maximum,terms(size(x)),total,multiplicity
   integer::i
   maximum=maxval(x);terms=0;multiplicity=real(count(x==maximum),dp)
   do i=1,size(x)
     if(x(i)==maximum)cycle
     terms(i)=exp(ieee_difference(x(i),maximum))
   end do
   total=numpy_sum(terms)
   if(total/=0)total=total/multiplicity
   value=(nb_log1p(total)+log(multiplicity))+maximum
 end function
end module
