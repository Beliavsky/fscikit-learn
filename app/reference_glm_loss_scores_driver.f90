program reference_glm_loss_scores_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:tweedie_regressor,poisson_regressor,gamma_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 use,intrinsic::ieee_exceptions
 implicit none
 integer::u,v,cases,case_id,n,family,format,rank,weights,nw,mutate
 real(dp)::power
 character(16)::link
 character(1024)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)cases
 do case_id=1,cases
  block
   class(tweedie_regressor),allocatable::model
   real(dp),allocatable::x(:,:),y(:),w(:)
   real(dp)::training(4,2),target(4),score
   type(csr_matrix)::rows
   type(csc_matrix)::columns
   type(ieee_status_type)::status
   logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
   integer::i,j,k,ns
   integer,allocatable::before(:),after(:)
   read(u,*)n,family,power,link,format,rank,weights,nw,mutate
   allocate(x(n,2),y(n),w(nw));read(u,*)x;read(u,*)y;read(u,*)w
   select case(family)
   case(0);allocate(tweedie_regressor::model)
   case(1);allocate(poisson_regressor::model)
   case(2);allocate(gamma_regressor::model)
   end select
   training=0;target=1.3_dp;model%power=power;model%link=link;model%max_iter=2
   call model%fit(training,target);model%coef_=[1._dp,0._dp];model%intercept_=0
   if(mutate/=0)then;model%power=3.5_dp;model%link='identity';end if
   if(format==1)rows=csr_from_dense(x)
   if(format==2)columns=csc_from_dense(x)
   if(format==3)then
    columns%n_rows=n;columns%n_cols=2;allocate(columns%indptr(3),columns%indices(4*n+2),columns%data(4*n+2))
    columns%indptr(1)=1;k=1
    do j=1,2
     do i=n,1,-1
      columns%indices(k:k+1)=i;columns%data(k:k+1)=[.25_dp*x(i,j),.75_dp*x(i,j)];k=k+2
     end do
     columns%indices(k)=1;columns%data(k)=0;k=k+1;columns%indptr(j+1)=k
    end do
   end if
   call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
   call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
   call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
   select case(format)
   case(0)
    if(rank==0)then
     if(weights==0)score=model%score(x,y)
     if(weights==1)score=model%score(x,y,w)
     if(weights==2)score=model%score(x,y,w(1))
    else
     if(weights==0)score=model%score(x,reshape(y,[n,1]))
     if(weights==1)score=model%score(x,reshape(y,[n,1]),w)
     if(weights==2)score=model%score(x,reshape(y,[n,1]),w(1))
    end if
   case(1)
    if(rank==0)then
     if(weights==0)score=model%score(rows,y)
     if(weights==1)score=model%score(rows,y,w)
     if(weights==2)score=model%score(rows,y,w(1))
    else
     if(weights==0)score=model%score(rows,reshape(y,[n,1]))
     if(weights==1)score=model%score(rows,reshape(y,[n,1]),w)
     if(weights==2)score=model%score(rows,reshape(y,[n,1]),w(1))
    end if
   case default
    if(rank==0)then
     if(weights==0)score=model%score(columns,y)
     if(weights==1)score=model%score(columns,y,w)
     if(weights==2)score=model%score(columns,y,w(1))
    else
     if(weights==0)score=model%score(columns,reshape(y,[n,1]))
     if(weights==1)score=model%score(columns,reshape(y,[n,1]),w)
     if(weights==2)score=model%score(columns,reshape(y,[n,1]),w(1))
    end if
   end select
   call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1);call ieee_set_status(status)
   call random_seed(get=after)
   write(v,'(3(i0,1x),es25.16e3)')case_id,merge(1,0,all(f0.eqv.f1).and.all(h0.eqv.h1)),merge(1,0,all(before==after)),score
  end block
 end do
end program
