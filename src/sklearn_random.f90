! Sampling algorithms: sklearn 1.6.1 utils/_random.pyx (BSD-3-Clause).
! Source credits Python random.sample and Robert Kern's reservoir algorithm:
! numpy-discussion, December 2010, message 054289. Retained attribution is in
! THIRD_PARTY_NOTICES.md, LICENSES/scikit-learn-COPYING and the Python license.
! Native typed RNG adapters and open-addressed membership storage are MIT.
module sklearn_random
  use sklearn_common,only:dp,require
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::sample_without_replacement
  interface sample_without_replacement
    module procedure sample_seeded,sample_seeded64,sample_state
  end interface
contains
  integer function choose_method(n_population,n_samples,method) result(kind)
    integer,intent(in)::n_population,n_samples
    character(*),optional,intent(in)::method
    character(:),allocatable::name
    real(dp)::ratio
    call require(n_population>=0,'sample population must be nonnegative')
    call require(n_samples>=0,'sample count must be nonnegative')
    call require(n_samples<=n_population,'sample count exceeds population')
    name='auto';if(present(method))name=method
    ratio=1
    if(n_population/=0)ratio=real(n_samples,dp)/n_population
    select case(name)
    case('auto')
      if(ratio>.01_dp.and.ratio<.99_dp)then
        kind=4
      else if(ratio<.2_dp)then
        kind=1
      else
        kind=2
      end if
    case('tracking_selection')
      kind=2
      if(ratio<.2_dp)kind=1
    case('reservoir_sampling')
      kind=2
    case('pool')
      kind=3
    case default
      call require(.false.,'unknown sampling method');kind=0
    end select
    ! Fortran blank-padding comparison must not accept a different source name.
    select case(name)
    case('auto');call require(len(name)==4,'unknown sampling method')
    case('tracking_selection');call require(len(name)==18,'unknown sampling method')
    case('reservoir_sampling');call require(len(name)==18,'unknown sampling method')
    case('pool');call require(len(name)==4,'unknown sampling method')
    end select
  end function
  function sample_seeded(n_population,n_samples,method,random_state) result(out)
    integer,intent(in)::n_population,n_samples
    character(*),optional,intent(in)::method
    integer,optional,intent(in)::random_state
    integer,allocatable::out(:)
    type(legacy_random_state)::rng
    integer::kind,seed
    kind=choose_method(n_population,n_samples,method)
    seed=0;if(present(random_state))seed=random_state
    call rng%seed(seed);out=draw_sample(n_population,n_samples,kind,rng)
  end function
  function sample_seeded64(n_population,n_samples,method,random_state) result(out)
    integer,intent(in)::n_population,n_samples
    character(*),optional,intent(in)::method
    integer(int64),intent(in)::random_state
    integer,allocatable::out(:)
    type(legacy_random_state)::rng
    integer::kind
    kind=choose_method(n_population,n_samples,method)
    call seed_legacy_uint32(rng,random_state)
    out=draw_sample(n_population,n_samples,kind,rng)
  end function
  function sample_state(n_population,n_samples,method,random_state) result(out)
    integer,intent(in)::n_population,n_samples
    character(*),optional,intent(in)::method
    type(legacy_random_state),intent(inout)::random_state
    integer,allocatable::out(:)
    integer::kind
    kind=choose_method(n_population,n_samples,method)
    out=draw_sample(n_population,n_samples,kind,random_state)
  end function
  function draw_sample(n_population,n_samples,kind,rng) result(out)
    integer,intent(in)::n_population,n_samples,kind
    type(legacy_random_state),intent(inout)::rng
    integer,allocatable::out(:),pool(:),slots(:)
    integer::i,j,temp,capacity,slot
    allocate(out(n_samples))
    select case(kind)
    case(1)
      if(n_samples==0)return
      capacity=8
      do while(capacity<2*n_samples)
        call require(capacity<=huge(capacity)/2,'sample tracking storage exceeds native range')
        capacity=capacity*2
      end do
      allocate(slots(capacity));slots=-1
      do i=1,n_samples
        do
          j=rng%integer_index(n_population)-1
          slot=1+int(modulo(int(j,int64)*2654435761_int64,int(capacity,int64)))
          do
            if(slots(slot)==-1.or.slots(slot)==j)exit
            slot=slot+1;if(slot>capacity)slot=1
          end do
          if(slots(slot)==j)cycle
          slots(slot)=j;out(i)=j;exit
        end do
      end do
    case(2)
      do i=0,n_samples-1
        out(i+1)=i
      end do
      ! Even an empty explicit reservoir draw advances the source RNG stream.
      do i=n_samples,n_population-1
        j=rng%integer_index(i+1)-1
        if(j<n_samples)out(j+1)=i
      end do
    case(3)
      allocate(pool(n_population))
      do i=0,n_population-1
        pool(i+1)=i
      end do
      do i=0,n_samples-1
        j=rng%integer_index(n_population-i)
        out(i+1)=pool(j);pool(j)=pool(n_population-i)
      end do
    case(4)
      allocate(pool(n_population))
      do i=0,n_population-1
        pool(i+1)=i
      end do
      do i=n_population,2,-1
        j=rng%integer_index(i);temp=pool(i);pool(i)=pool(j);pool(j)=temp
      end do
      out=pool(:n_samples)
    end select
  end function
end module
