program reference_csc_glm_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:tweedie_regressor,poisson_regressor,gamma_regressor
 use sklearn_csc,only:csc_matrix
 implicit none
 class(tweedie_regressor),allocatable::model
 type(csc_matrix)::x,query
 real(dp),allocatable::y(:,:),w(:),qy(:),qw(:),prediction(:)
 integer::u,v,steps,step,n,t,k,rank,weights,intercept,warm,cap,ns,family
 integer,allocatable::before(:),after(:)
 real(dp)::power,alpha,tol
 character(16)::link,solver
 character(1024)::file
 character(20)::prefix
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 read(u,*)steps
 do step=1,steps
  read(u,*)family,power,link,solver,rank,weights,intercept,warm,alpha,tol,cap,n,t
  if(step==1)then
   select case(family)
   case(0);allocate(tweedie_regressor::model)
   case(1);allocate(poisson_regressor::model)
   case(2);allocate(gamma_regressor::model)
   end select
  end if
  allocate(y(n,t),w(n));read(u,*)y;read(u,*)w;call read_csc(x);call read_csc(query)
  allocate(qy(query%n_rows),qw(query%n_rows));read(u,*)qy;read(u,*)qw
  model%power=power;model%link=link;model%solver=solver;model%alpha=alpha;model%tol=tol;model%max_iter=cap;model%fit_intercept=intercept/=0;model%warm_start=warm/=0
  if(rank==0)then
   select case(weights)
   case(0);call model%fit(x,y(:,1))
   case(1);call model%fit(x,y(:,1),w)
   case(2);call model%fit(x,y(:,1),w(1))
   end select
  else
   select case(weights)
   case(0);call model%fit(x,y)
   case(1);call model%fit(x,y,w)
   case(2);call model%fit(x,y,w(1))
   end select
  end if
  write(prefix,'(i0,a)')step,'_'
  prediction=model%predict(query)
  call emit('coef',model%coef_);call emit('parameters',[model%intercept_,model%power_,real(merge(1,0,model%link_=='log'),dp)])
  call emit('prediction',prediction);call emit('fallback',[real(merge(1,0,index(model%optimization_message_,'Newton->L-BFGS')==1),dp)])
  call emit('metadata',real([model%n_features_in_,model%n_iter_,merge(1,0,model%converged_)],dp))
  if(rank==0)then
   call emit('scores',[model%score(query,qy),model%score(query,qy,qw)])
  else
   call emit('scores',[model%score(query,reshape(qy,[size(qy),1])),model%score(query,reshape(qy,[size(qy),1]),qw)])
  end if
  call emit_csc('input',x);call emit_csc('query',query);call emit('target',reshape(y,[size(y)]));call emit('weights',w)
  call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
  deallocate(y,w,qy,qw)
 end do
contains
 subroutine read_csc(a)
  type(csc_matrix),intent(out)::a
  integer::nnz,ptr
  read(u,*)a%n_rows,a%n_cols,nnz,ptr;allocate(a%indptr(ptr),a%indices(nnz),a%data(nnz))
  read(u,*)a%indptr;read(u,*)a%indices;read(u,*)a%data
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)trim(prefix)//name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
end program
