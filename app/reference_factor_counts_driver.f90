program reference_factor_counts_driver
 use sklearn_common,only:dp
 use sklearn_factor_analysis,only:factor_analysis
 use,intrinsic::ieee_exceptions
 implicit none
 type(factor_analysis)::model
 real(dp),allocatable::x(:,:),q(:,:),z(:,:),cov(:,:)
 logical::flags(size(ieee_all)),halting(size(ieee_all)),now_flags(size(ieee_all)),now_halting(size(ieee_all))
 integer::u,v,n,p,k,solver,rotation,limit
 character(1024)::arg
 call get_command_argument(1,arg);open(newunit=u,file=trim(arg),status='old')
 call get_command_argument(2,arg);open(newunit=v,file=trim(arg),status='replace')
 read(u,*)n,p,k,solver,rotation,limit;allocate(x(n,p),q(3,p));read(u,*)x;read(u,*)q;close(u)
 model%n_components=k;model%max_iter=limit;model%tol=0;model%iterated_power=3
 if(solver==1)model%svd_method='randomized'
 if(rotation==1)model%rotation='varimax'
 if(rotation==2)model%rotation='quartimax'
 call ieee_set_flag(ieee_all,.false.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,halting)
 call model%fit(x)
 call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_halting)
 if(.not.all(flags.eqv.now_flags).or..not.all(halting.eqv.now_halting))error stop 'FA fit changed IEEE state'
 if(model%n_components/=k)error stop 'FA fit changed requested components'
 write(v,*)size(model%components_,1),model%n_iter_,merge(1,0,model%converged_)
 write(v,*)model%components_;write(v,*)model%mean_;write(v,*)model%noise_variance_;write(v,*)model%loglike_
 cov=model%get_covariance();write(v,*)cov
 z=model%transform(q);write(v,*)z
 close(v)
end program
