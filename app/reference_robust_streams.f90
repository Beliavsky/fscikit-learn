program reference_robust_streams
  use sklearn_common,only:dp
  use sklearn_robust_covariance,only:fast_mcd,min_cov_det,elliptic_envelope
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(min_cov_det)::model
  type(elliptic_envelope)::envelope
  type(legacy_random_state),target::rng,other
  type(legacy_random_state),pointer::chosen
  real(dp),allocatable::x(:,:),query(:,:),location(:),covariance(:,:),dist(:)
  logical,allocatable::support(:)
  integer,allocatable::labels(:)
  real(dp)::fraction,contamination,warm,normal,uniform
  integer(int64)::seed,bits
  integer::n,p,nq,cache,center,store,steps,input,output,op,selected,k,i,j
  character(1024)::path
  character(32)::prefix
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)n,p,nq,seed,cache,center,store,steps,fraction,contamination
  allocate(x(n,p),query(nq,p))
  do i=1,n
    read(input,*)x(i,:)
  end do
  do i=1,nq
    read(input,*)query(i,:)
  end do
  call seed_legacy_uint32(rng,seed);call other%seed(123);if(cache/=0)warm=rng%normal()
  model%support_fraction=fraction;envelope%support_fraction=fraction
  model%assume_centered=center/=0;envelope%assume_centered=center/=0
  model%store_precision=store/=0;envelope%store_precision=store/=0;envelope%contamination=contamination
  do k=1,steps
    read(input,*)op,selected;chosen=>null()
    if(selected==1)chosen=>rng
    if(selected==2)chosen=>other
    model%random_state=7;envelope%random_state=7
    if(selected/=0)then
      model%random_state=-1;envelope%random_state=-1
    end if
    print '(a,i0)','robust_stage ',k;write(prefix,'(i0,a)')k,'_'
    if(op==0)then
      if(associated(chosen))then
        call fast_mcd(x,location,covariance,support,dist,support_fraction=fraction,random_state=chosen)
      else
        call fast_mcd(x,location,covariance,support,dist,support_fraction=fraction,random_state=7)
      end if
      call vector('location',location);call matrix('covariance',covariance)
      call vector('support',real(merge(1,0,support),dp));call vector('dist',dist)
    else if(op==1)then
      call model%fit(x,random_state=chosen)
      call vector('raw_location',model%raw_location_);call matrix('raw_covariance',model%raw_covariance_)
      call vector('raw_support',real(merge(1,0,model%raw_support_),dp));call vector('location',model%location_)
      call matrix('covariance',model%covariance_);call vector('support',real(merge(1,0,model%support_),dp))
      call vector('dist',model%dist_);call matrix('precision',model%get_precision())
      call vector('query_dist',model%mahalanobis(query))
    else
      if(op==2)then
        call envelope%fit(x,random_state=chosen);labels=envelope%predict(query)
      else
        labels=envelope%fit_predict(x,random_state=chosen);call vector('training_labels',real(labels,dp))
        call vector('training_decision',envelope%decision_function(x))
        labels=envelope%predict(query)
      end if
      call vector('raw_location',envelope%raw_location_);call matrix('raw_covariance',envelope%raw_covariance_)
      call vector('raw_support',real(merge(1,0,envelope%raw_support_),dp));call vector('location',envelope%location_)
      call matrix('covariance',envelope%covariance_);call vector('support',real(merge(1,0,envelope%support_),dp))
      call vector('dist',envelope%dist_);call matrix('precision',envelope%get_precision())
      call vector('score_samples',envelope%score_samples(query));call vector('decision',envelope%decision_function(query))
      call vector('labels',real(labels,dp));call vector('offset',[envelope%offset_])
    end if
    do j=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32();call vector('tail'//achar(48+j),[normal,uniform,real(bits,dp)])
      normal=other%normal();uniform=other%uniform();bits=other%raw_uint32();call vector('other'//achar(48+j),[normal,uniform,real(bits,dp)])
    end do
  end do
  close(input);close(output)
contains
  subroutine matrix(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(output,'(a,1x,*(es25.16e3,1x))')trim(prefix)//name,a
  end subroutine
end program
