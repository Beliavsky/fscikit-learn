program reference_factor_economy_driver
  use sklearn_common,only:dp
  use sklearn_factor_analysis,only:factor_analysis
  use,intrinsic::ieee_exceptions
  implicit none
  type(factor_analysis)::model
  real(dp),allocatable::x(:,:),q(:,:),z(:,:)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
  integer::input,output,n,p,k,solver,rotation,limit,seed,power,noise,i
  real(dp)::tol
  character(1024)::path
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)n,p,k,solver,rotation,limit,seed,power,noise,tol
  allocate(x(n,p),q(3,p));read(input,*)x;read(input,*)q
  model%n_components=k;model%max_iter=limit;model%random_state=seed;model%iterated_power=power;model%tol=tol
  if(solver==1)model%svd_method='randomized'
  if(rotation==1)model%rotation='varimax'
  if(rotation==2)model%rotation='quartimax'
  if(noise/=0)then
    allocate(model%noise_variance_init(p));read(input,*)model%noise_variance_init
  end if
  close(input)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call model%fit(x);z=model%transform(q)
  call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
  if(.not.all(flags.eqv.now_flags).or..not.all(modes.eqv.now_modes))error stop 'FactorAnalysis economy fit/transform changed IEEE state'
  call vector('meta',real([model%n_iter_,merge(1,0,model%converged_),size(model%components_,1)],dp))
  call matrix('components',model%components_);call vector('mean',model%mean_);call vector('noise',model%noise_variance_)
  call vector('history',model%loglike_);call matrix('query',z)
  close(output)
contains
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(output,'(a,1x,*(es25.16e3,1x))')name,a
  end subroutine
  subroutine matrix(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
end program
