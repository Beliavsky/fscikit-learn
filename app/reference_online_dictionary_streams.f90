program reference_online_dictionary_streams
  use sklearn_common,only:dp
  use sklearn_dictionary,only:mini_batch_dictionary_learning,mini_batch_sparse_pca,dict_learning_online,online_dictionary_result
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(mini_batch_dictionary_learning)::model
  type(mini_batch_sparse_pca)::pca
  type(online_dictionary_result)::result
  type(legacy_random_state),target::rng,other
  integer(int64)::seed,bits
  integer::n,p,k,mode,limit,borrowed,cache,warm,pd,pc,action,shuffle,batch,switch,op,step,j,nevents,ops(8),route
  real(dp)::alpha,normal,uniform
  real(dp),allocatable::x(:,:),q(:,:),d(:,:),values(:,:),events(:,:)
  character(4)::method
  character(20)::prefix
  read(*,*)n,p,k,mode,limit,seed,borrowed,cache,warm,pd,pc,action,shuffle,batch,switch,route,method,alpha
  allocate(x(n,p),q(3,p),d(k,p),events(6,max(1,limit*(max(n,p)+1)+1)))
  read(*,*)x;read(*,*)q;read(*,*)d
  call seed_legacy_uint32(rng,seed);call other%seed(123)
  if(cache/=0)normal=rng%normal()
  model%n_components=k;model%alpha=alpha;model%max_iter=limit;model%tol=0;model%max_no_improvement=-1
  model%fit_algorithm=method;model%transform_algorithm='lasso_'//trim(method);model%transform_alpha=alpha
  model%positive_dict=pd/=0;model%positive_code=pc/=0;model%random_state=7;model%batch_size=batch;model%shuffle=shuffle/=0
  if(warm/=0)model%dict_init=d
  if(borrowed/=0)model%random_state=-1
  if(action>=0)model%callback=>callback
  pca%n_components=k;pca%alpha=alpha;pca%max_iter=limit;pca%tol=0;pca%max_no_improvement=-1;pca%method=method
  pca%random_state=model%random_state;pca%batch_size=batch;pca%shuffle=shuffle/=0
  if(action>=0)pca%callback=>callback
  select case(route)
  case(0);ops=[3,4,2,4,3,2,4,3]
  case(1);ops=[1,2,2,4,1,2,4,1]
  case default;ops=[2,2,4,2,3,2,4,2]
  end select
  do step=1,8
    write(prefix,'(i0,a)')step,'_';nevents=0;op=ops(step)
    if(mode==0.or.mode==5)then
      if(borrowed/=0)then
        result=dict_learning_online(x,k,alpha=alpha,max_iter=limit,return_code=mode==0,dict_init=model%dict_init, &
          callback=model%callback,batch_size=batch,shuffle=shuffle/=0,method=method,random_state=active(), &
          positive_dict=pd/=0,positive_code=pc/=0,tol=0._dp,max_no_improvement=-1)
      else
        result=dict_learning_online(x,k,alpha=alpha,max_iter=limit,return_code=mode==0,dict_init=model%dict_init, &
          callback=model%callback,batch_size=batch,shuffle=shuffle/=0,method=method,random_state=7, &
          positive_dict=pd/=0,positive_code=pc/=0,tol=0._dp,max_no_improvement=-1)
      end if
      call matrix('components',result%dictionary)
      if(mode==0)call matrix('result',result%code)
      ! Functional API returns no iteration counters; callback events check the path.
    else if(mode<=2)then
      select case(op)
      case(1);call model%fit(x,random_state=active())
      case(2)
        if(switch==2.and.step>1)then
          call model%partial_fit(x)
        else
          call model%partial_fit(x,random_state=active())
        end if
      case(3);values=model%fit_transform(x,random_state=active());call matrix('result',values)
      case(4);values=model%transform(q);call matrix('result',values)
      end select
      call matrix('components',model%components_);call matrix('a',model%a_);call matrix('b',model%b_)
      call vector('meta',real([int(model%n_steps_),int(model%n_iter_),model%n_features_in_,model%n_components_,model%batch_size_],dp))
      call vector('convergence',[model%ewa_cost_,model%ewa_cost_min_,real(model%no_improvement_,dp)])
    else
      if(mode==3)then
        values=pca%fit_transform(x,random_state=active());call matrix('result',values)
      else
        call pca%fit(x,random_state=active())
      end if
      call matrix('components',pca%components_);call vector('mean',pca%mean_)
      call vector('meta',real([int(pca%n_iter_),pca%n_features_in_,pca%n_components_],dp))
      values=pca%transform(q);call matrix('query',values);call matrix('inverse',pca%inverse_transform(values))
    end if
    call matrix('events',events(:,:nevents))
    do j=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32()
      call vector('tail'//achar(48+j),[normal,uniform,real(bits,dp)])
      normal=other%normal();uniform=other%uniform();bits=other%raw_uint32()
      call vector('other'//achar(48+j),[normal,uniform,real(bits,dp)])
    end do
  end do
contains
  function active()result(ptr)
    type(legacy_random_state),pointer::ptr
    ptr=>null()
    if(borrowed/=0)then
      ptr=>rng
      if(switch==1.and.step>1)ptr=>other
    end if
  end function
  subroutine callback(i,cost,dictionary,a,b)
    integer(int64),intent(in)::i
    real(dp),intent(in)::cost
    real(dp),intent(inout)::dictionary(:,:),a(:,:),b(:,:)
    real(dp)::draw
    if(action==1.and.i==0)dictionary=.99_dp*dictionary
    draw=0
    if(action==2)draw=rng%normal()
    nevents=nevents+1;events(:,nevents)=[real(i,dp),cost,sum(dictionary),sum(a),sum(b),draw]
  end subroutine
  subroutine matrix(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    print '(a,1x,*(es26.17e3,1x))',trim(prefix)//name,a
  end subroutine
end program
